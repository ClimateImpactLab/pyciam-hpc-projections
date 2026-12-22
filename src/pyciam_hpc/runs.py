"""The runs of a runs file: each a run folder, with the layers that resolve its config and
the job each of its stages asks for. The workflow makes a job of each stage of each run.

The file names a site and lists runs. A run names its project and may give a subset,
scenarios, existing results, an engine, the land values of 2000, any other key of the
config under `set`, a partition, and the jobs of its stages. What a run does not give
comes from the defaults of its project.
"""

import json
import shlex
import tomllib
import typing
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import MappingProxyType

from pyciam_hpc import config as cfg
from pyciam_hpc import manifest
from pyciam_hpc.config import MEMORY, ConfigError
from pyciam_hpc.paths import RUN_ID, STAGES, RunPaths, fill, wanted

RUNS = Path(__file__).resolve().parents[2] / "config" / "runs.toml"

# the keys of a run that stand for one key of the config
SHORT = {"engine": "engine", "land_2000": "socioeconomics.land_2000"}
KEYS = {"name", "project", "subset", "scenarios", "existing", "set", "partition", "jobs", *SHORT}


@dataclass(frozen=True)
class StageJob:
    """What the job of a stage asks for: cores, each running a task at a time; memory a
    core; and minutes."""

    cpus: int
    mem: str
    minutes: int

    @property
    def mem_mb(self):
        return self.cpus * int(self.mem[:-1]) * (1024 if self.mem[-1] == "G" else 1)


@dataclass(frozen=True)
class Run:
    name: str
    site: str
    project: str
    subset: str | None
    scenarios: tuple[str, ...] | None
    overrides: tuple[str, ...]
    existing: tuple[str, ...]
    partition: str | None
    jobs: typing.Mapping[str, StageJob]

    @cached_property
    def config(self):
        return cfg.resolve(
            self.site, self.project, self.subset, self.overrides, self.scenarios, self.existing
        )

    @cached_property
    def paths(self):
        return RunPaths(self.config, self.name)

    @cached_property
    def steps(self):
        """{stage: the names of its steps that the run has to make}, for the stages with any."""
        plan = self.paths.plan()
        made, out = wanted(plan), {}
        for step in plan:
            if step.name in made:
                out.setdefault(step.stage, []).append(step.name)
        return out

    @property
    def layers(self):
        """The words that resolve this run for the CLI."""
        words = ["--site", self.site, "--project", self.project]
        if self.subset:
            words += ["--subset", self.subset]
        words += ["--scenarios", *(scenario.id for scenario in self.config.scenarios)]
        for flag, values in (("--set", self.overrides), ("--existing", self.existing)):
            for value in values:
                words += [flag, value]
        return [*words, "--run-id", self.name]

    def marker(self, stage):
        """The file that says a stage of the run is finished."""
        return self.paths.run / "snakemake" / f"{stage}-{STAGES[stage]}.done"

    def before(self, stage):
        """The markers a stage waits for: that of the run's stage before it."""
        earlier = [number for number in self.steps if number < stage]
        return [self.marker(max(earlier))] if earlier else []

    def job(self, stage):
        name = STAGES[stage]
        if name not in self.jobs:
            raise ConfigError(f"runs: {self.name} has no job for its stage {name}")
        return self.jobs[name]

    @property
    def slurm(self):
        """The partition of the run's jobs and its QOS, and the site's account; nothing
        where the site does not run jobs."""
        slurm = self.config.site.slurm
        if slurm is None:
            return {}
        partition = self.partition or next(iter(slurm.partitions))
        if partition not in slurm.partitions:
            raise ConfigError(
                f"runs: {self.name}: partition {partition!r} is not one of "
                f"{', '.join(slurm.partitions)}"
            )
        qos = slurm.partitions[partition].qos
        return {"slurm_account": slurm.account, "slurm_partition": partition, "qos": qos}

    def shell(self, stage, workers):
        """The commands of a stage's job: the site's setup, then the stage through the CLI."""
        slurm = self.config.site.slurm
        run = f"{command(self.config, self.paths)} stage {shlex.join(self.layers)} {stage}"
        return "\n".join(
            [
                # the setup's module commands do not survive unset variables
                "set +eu",
                slurm.setup if slurm else "",
                "set -euo pipefail",
                # the image binds the outputs root, which has to exist
                f"mkdir -p {shlex.quote(str(self.paths.outputs))}",
                f"cd {shlex.quote(str(manifest.REPO))}",
                f"{run} --workers {workers}",
            ]
        )


def command(config, paths):
    """How the site runs the package for a run: its command, with the roots, the clone
    and the image of the run's engine. A site without jobs runs it as it is installed."""
    slurm = config.site.slurm
    if slurm is None:
        return "python -m pyciam_hpc"
    if config.engine not in slurm.images:
        raise ConfigError(f"site.slurm.images has no {config.engine}")
    values = {name: str(path) for name, path in paths.roots.items()}
    values["repo"] = str(manifest.REPO)
    values["image"] = fill(slurm.images[config.engine], values, "site.slurm.images")
    return fill(slurm.command, values, "site.slurm.command")


def load(path=RUNS):
    """{name: Run} of a runs file, in its order."""
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"{path}: {e}") from None
    unknown = sorted(set(data) - {"site", "defaults", "run"})
    if unknown:
        raise ConfigError(f"{path}: unknown keys {', '.join(unknown)}")
    if not isinstance(data.get("site"), str):
        raise ConfigError(f"{path}: site names the file of config/sites")
    defaults = data.get("defaults", {})
    runs = {}
    for table in data.get("run", []):
        where = f"{path}: run {table.get('name')!r}"
        unknown = sorted(set(table) - KEYS)
        if unknown:
            raise ConfigError(f"{where}: unknown keys {', '.join(unknown)}")
        for key in ("name", "project"):
            if not isinstance(table.get(key), str):
                raise ConfigError(f"{where}: {key} is missing")
        if not RUN_ID.fullmatch(table["name"]):
            raise ConfigError(f"{where}: letters, digits, '.', '_' and '-' only")
        if table["name"] in runs:
            raise ConfigError(f"{where}: named twice")
        runs[table["name"]] = _run(data["site"], table, defaults.get(table["project"], {}), where)
    if not runs:
        raise ConfigError(f"{path} lists no run")
    return runs


def _run(site, table, defaults, where):
    unknown = sorted(set(defaults) - (KEYS - {"name", "project"}))
    if unknown:
        raise ConfigError(f"{where}: its project's defaults have unknown keys {', '.join(unknown)}")

    def merged(key):
        return {**defaults.get(key, {}), **table.get(key, {})}

    given = {**defaults, **table}
    sets = merged("set")
    for short, key in SHORT.items():
        if short in given:
            sets[key] = given[short]
    jobs = {}
    for stage, job in merged("jobs").items():
        if stage not in STAGES.values():
            raise ConfigError(
                f"{where}: jobs.{stage} is no stage; stages are {', '.join(STAGES.values())}"
            )
        try:
            jobs[stage] = StageJob(**job)
        except TypeError:
            raise ConfigError(f"{where}: jobs.{stage} takes cpus, mem and minutes") from None
        ok = all(isinstance(v, int) and v > 0 for v in (jobs[stage].cpus, jobs[stage].minutes))
        if not ok or not MEMORY.fullmatch(str(jobs[stage].mem)):
            raise ConfigError(
                f"{where}: jobs.{stage}: cpus and minutes are positive, and mem is like 4G"
            )
    scenarios = given.get("scenarios")
    return Run(
        name=table["name"],
        site=site,
        project=table["project"],
        subset=given.get("subset"),
        scenarios=None if scenarios is None else tuple(scenarios),
        overrides=tuple(f"{key}={_toml(value)}" for key, value in sets.items()),
        existing=tuple(f"{step}={text}" for step, text in merged("existing").items()),
        partition=given.get("partition"),
        jobs=MappingProxyType(jobs),
    )


def _toml(value):
    """A value as the text an override reads back."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(_toml(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{json.dumps(k)} = {_toml(v)}" for k, v in value.items()) + "}"
    return json.dumps(value) if isinstance(value, str) else repr(value)


def listing(runs):
    """Lines that say, run by run, what each stage's job runs and asks for, and the most
    core hours they take together."""
    lines, total, jobs = [], 0.0, 0
    for run in runs.values():
        config = run.config
        about = f"{config.project}, {config.subset.name}, engine {config.engine}"
        lines.append(f"{run.name}: {about}, config {config.hash[:12]}")
        lines.append(f"  run folder {run.paths.run}")
        for stage, steps in run.steps.items():
            job, where = run.job(stage), run.slurm.get("slurm_partition", "here")
            hours = job.cpus * job.minutes / 60
            total, jobs = total + hours, jobs + 1
            lines.append(
                f"  stage {stage} {STAGES[stage]}: {job.cpus} cores, {job.mem_mb // 1024} GB, "
                f"{job.minutes} min on {where} (at most {hours:.1f} core hours): "
                f"{', '.join(steps)}"
            )
    lines.append(f"{len(runs)} runs, {jobs} jobs, at most {total:.0f} core hours")
    return lines
