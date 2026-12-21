"""Run configuration: layered TOML files resolved into one frozen config.

Unknown keys fail and overrides must name a key the files set, so a typo is an error.
"""

import collections.abc
import copy
import dataclasses
import hashlib
import json
import re
import tomllib
import types
import typing
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pyciam_hpc import deflator, registry

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

# where the vsl of the stage 2 stores comes from: the input store, or income and [vsl]
VSL_SOURCES = ("store", "income")
VSL_SCALINGS = ("epa_scaled", "iso", "popavg", "row", "fixed")
# What the stages support; a run refuses the rest before anything starts.
SUPPORTED_VSL_SOURCES = ("store",)
# where income and population come from: the input store as it is, or a panel
SOCIOECONOMICS_SOURCES = ("store", "panel")
# the years of a trajectory a run stores: every one, or those a bin of the map reads
KEEPS = ("all", "bins")
# what the costs of the chosen case price, which a run can store beside them
QUANTITIES = (
    "storm_deaths",
    "storm_capital",
    "people_displaced",
    "capital_abandoned",
    "land_lost",
    "wetland_lost",
    "height",
)
# what a region without income in the panel takes
INCOME_FILLS = ("national", "none")
# the land and wetland values of 2000 in a store built from a panel: the input store's,
# or those scaled by the panel's income and population of 2000 over the store's
LANDS_2000 = ("store", "income-population", "income-without-pwt")
MEMORY = re.compile(r"[1-9]\d*[MG]")


class ConfigError(ValueError):
    pass


# Marks a field added after 0.1.0. At its default it is left out of the hash, so a config
# that does not set it keeps the hash it had.
LATER = MappingProxyType({"later": True})


@dataclass(frozen=True)
class Roots:
    cil: str
    project: str
    inputs: str
    outputs: str
    work: str


@dataclass(frozen=True)
class Job:
    """What a step's jobs ask for. task_seconds is the time of one task, a store step being
    one task; shards is the size of a task step's array; cpus is the tasks an element runs
    at once, each in a process with a core and mem of its own. Where the tasks of a step
    differ in size, a process takes task_mem more for each unit of the largest's."""

    task_seconds: int
    mem: str
    shards: int = 1
    cpus: int = 1
    task_mem: str | None = None


@dataclass(frozen=True)
class Partition:
    """A partition and the QOS its jobs take. A user's jobs may hold `nodes` of its nodes
    at once, each of node_cores cores and node_mem, ask for `hours` at most, and be
    `jobs` submitted at a time (0: any number)."""

    qos: str
    nodes: int
    node_cores: int
    node_mem: str
    hours: int
    jobs: int = 0


@dataclass(frozen=True)
class Slurm:
    """How a site runs steps as SLURM jobs. The first partition is the default; command
    runs the package and may name the roots, {repo} and {image}. projects holds, by
    project, the steps that take there something else than jobs says."""

    account: str
    partitions: typing.Mapping[str, Partition]
    rounds: int
    setup: str
    command: str
    images: typing.Mapping[str, str]
    jobs: typing.Mapping[str, Job]
    projects: typing.Mapping[str, typing.Mapping[str, Job]] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True)
class Site:
    name: str
    read_only: tuple[str, ...]
    roots: Roots
    slurm: Slurm | None = None


@dataclass(frozen=True)
class Grid:
    seg_var: str
    agg_var: str
    mc_dim: str


@dataclass(frozen=True)
class SLR:
    """name is what pyCIAM calls the SLR store. no_vlm_scenario is the scenario of that
    store that a store of sea level without land motion repeats: their difference is the
    sea level without climate change."""

    name: str
    no_vlm_scenario: str = dataclasses.field(default="", metadata=LATER)


@dataclass(frozen=True)
class Chunks:
    seg: int
    sample: int
    refa_seg: int
    optimize_sample: int


@dataclass(frozen=True)
class Dollars:
    store_year: int
    output_year: int


@dataclass(frozen=True)
class VSL:
    source: str
    base: float
    base_year: int
    scaling: str
    elasticity: float


@dataclass(frozen=True)
class Output:
    years: tuple[int, ...]
    ssps: tuple[str, ...]
    cases: tuple[str, ...]
    iam_names: typing.Mapping[str, str]
    # the physical quantities stored beside the costs, of QUANTITIES
    physical: tuple[str, ...] = dataclasses.field(default=(), metadata=LATER)


@dataclass(frozen=True)
class Trajectories:
    """A run of the SLR trajectories a GMSL bin map selects, each a scenario and sample of
    the SLR store, with the sea level without climate change of each of their samples. A
    task takes `chunk` of them and gives pyCIAM `batch` at a time. elev_slices is how many
    elevation slices pyCIAM takes at once, 0 for all of them.

    keep says which years of a trajectory the stores hold: "all", or "bins" for the years
    a bin of the map reads it in, the others null. The impact regions of `whole` keep
    every year even then."""

    chunk: int
    batch: int
    elev_slices: int = 0
    keep: str = dataclasses.field(default="all", metadata=LATER)
    whole: tuple[str, ...] = dataclasses.field(default=(), metadata=LATER)


@dataclass(frozen=True)
class Debug:
    """What a run keeps beyond its results. For the segments named, the step that decides
    the least-cost case also writes the costs of every case and cost type."""

    segments: tuple[str, ...] = ()


@dataclass(frozen=True)
class Socioeconomics:
    """Where income and population come from. With source "store" they are the input
    store's, and the population by impact region that of inputs.population and
    inputs.national_population. With "panel" they are those of inputs.panel, by SSP,
    region, model and year, and the rest of the table says how the IR store is built
    from it. income names its variables of income per capita, in dollars of dollar_year;
    a region's income is the first of them with a positive value. A region with none
    takes `fill`: "national", its country's income, or "none", no income and the vsl of
    the input store. vsl_over_income is a region's vsl over its income.

    land_2000 says what the land and wetland values of 2000 are, which a rule grows from
    then on: "store", the input store's; "income-population", those times the panel's
    income of 2000 over the store's and the same for population, each to the power the
    rule gives a lasting change, in every country; "income-without-pwt", those times the
    income ratio alone, in the countries the Penn World Table lacks."""

    source: str
    income: tuple[str, ...]
    dollar_year: int
    fill: str
    vsl_over_income: float
    land_2000: str = dataclasses.field(default="store", metadata=LATER)


@dataclass(frozen=True)
class Subset:
    """A smaller run: whole segments, and the first samples of the SLR store (0 is all)
    or, of the trajectories of a bin map, those of some of its years and batches (none
    is all)."""

    name: str = "full"
    segments: tuple[str, ...] = ()
    samples: int = 0
    years: tuple[int, ...] = dataclasses.field(default=(), metadata=LATER)
    batches: tuple[int, ...] = dataclasses.field(default=(), metadata=LATER)


@dataclass(frozen=True)
class Config:
    site: Site
    project: str
    engine: str
    scenarios: tuple[registry.Scenario, ...]
    grid: Grid
    slr: SLR
    chunks: Chunks
    dollars: Dollars
    vsl: VSL
    output: Output
    inputs: typing.Mapping[str, str]
    params: typing.Mapping[str, Any]
    existing: typing.Mapping[str, Any] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )
    subset: Subset = Subset()
    trajectories: Trajectories | None = dataclasses.field(default=None, metadata=LATER)
    debug: Debug | None = dataclasses.field(default=None, metadata=LATER)
    socioeconomics: Socioeconomics | None = dataclasses.field(default=None, metadata=LATER)
    # the project whose stages run: this one, or the one its file names
    stages: str = ""

    def to_dict(self):
        return _plain(self)

    @property
    def from_panel(self):
        """Whether income and population are a panel's rather than the input store's."""
        return self.socioeconomics is not None and self.socioeconomics.source == "panel"

    @property
    def hash(self):
        """sha256 of what decides the stores' contents.

        Not the site, which only says where they are, nor the scenarios, whose
        stores are named by scenario, nor the stages, which the project decides.
        """
        payload = _plain(self, hashing=True)
        payload = {k: v for k, v in payload.items() if k not in ("site", "scenarios", "stages")}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()


def resolve(site, project, subset=None, overrides=(), scenarios=None, existing=(), config_dir=None):
    """The config of a run, from layer names under config_dir, by default CONFIG_DIR.

    existing holds STEP=PATH texts, added to the files' [existing] table.
    """
    config_dir = Path(config_dir or CONFIG_DIR)
    merged = {"site": _read(config_dir / "sites", site)}
    _merge(merged, _read(config_dir / "projects", project))
    stages = merged.get("stages", project)
    if subset:
        _merge(merged, _read(config_dir / "subsets", subset))
    for text in overrides:
        _override(merged, text)
    for text in existing:
        step, sep, path = text.partition("=")
        if not sep or not step.strip() or not path.strip():
            raise ConfigError(f"existing result {text!r} is not STEP=PATH")
        merged.setdefault("existing", {})[step.strip()] = path.strip()
    if scenarios is not None:
        merged["scenarios"] = list(scenarios)

    if merged.get("project") != project:
        raise ConfigError(f"projects/{project}.toml sets project = {merged.get('project')!r}")
    if merged.get("stages", project) != stages:
        raise ConfigError("stages: a project's file sets it, in config/projects")
    merged["stages"] = _stages(config_dir, project, stages, merged.get("engine"))
    merged["scenarios"] = _scenarios(merged.get("scenarios"), project, config_dir)

    config = _build(Config, merged, "")
    _check(config)
    return config


def _check(config):
    chunks, vsl, dollars = config.chunks, config.vsl, config.dollars
    for name in ("seg", "sample", "refa_seg", "optimize_sample"):
        if getattr(chunks, name) < 1:
            raise ConfigError(f"chunks.{name} must be positive")
    if chunks.optimize_sample % chunks.sample:
        raise ConfigError(
            f"chunks.optimize_sample = {chunks.optimize_sample} is not a multiple of "
            f"chunks.sample = {chunks.sample}"
        )
    if config.subset.samples < 0:
        raise ConfigError("subset.samples must not be negative")
    unknown = sorted(set(config.output.physical) - set(QUANTITIES))
    if unknown:
        raise ConfigError(
            f"output.physical: {', '.join(unknown)} not among {', '.join(QUANTITIES)}"
        )
    if config.trajectories is None:
        if config.output.physical:
            raise ConfigError("output.physical: only a project with trajectories stores them")
        if config.subset.years or config.subset.batches:
            raise ConfigError(
                "subset.years and subset.batches are years and batches of a bin map; "
                "the project has none"
            )
        if config.debug and config.debug.segments:
            raise ConfigError("debug.segments keeps what only a project with trajectories drops")
        rescaled = [s.id for s in config.scenarios if s.method == "rescale"]
        if rescaled:
            raise ConfigError(
                f"scenarios: {rescaled[0]} rescales costs that only a project with "
                "trajectories holds by case"
            )
    else:
        t = config.trajectories
        if min(t.chunk, t.batch) < 1 or t.elev_slices < 0:
            raise ConfigError(
                "trajectories: chunk and batch must be positive and elev_slices not negative"
            )
        if t.keep not in KEEPS:
            raise ConfigError(f"trajectories.keep = {t.keep!r} is not one of {', '.join(KEEPS)}")
        if t.whole and t.keep == "all":
            raise ConfigError('trajectories.whole names regions kept whole when keep = "bins"')
    try:
        deflator.factor(dollars.store_year, dollars.output_year)
        deflator.factor(vsl.base_year, dollars.store_year)
    except ValueError as e:
        raise ConfigError(f"dollars: {e}") from None
    if vsl.source not in VSL_SOURCES:
        raise ConfigError(f"vsl.source = {vsl.source!r} is not one of {', '.join(VSL_SOURCES)}")
    if vsl.source not in SUPPORTED_VSL_SOURCES:
        raise ConfigError(f"vsl.source = {vsl.source!r}: the stages do not support it")
    if vsl.scaling not in VSL_SCALINGS:
        raise ConfigError(f"vsl.scaling = {vsl.scaling!r} is not one of {', '.join(VSL_SCALINGS)}")
    if vsl.base <= 0 or vsl.elasticity < 0:
        raise ConfigError("vsl: base must be positive and elasticity not negative")
    if config.socioeconomics:
        _check_socioeconomics(config.socioeconomics, dollars)
    if config.site.slurm:
        _check_slurm(config.site.slurm)


def _check_socioeconomics(panel, dollars):
    if panel.source not in SOCIOECONOMICS_SOURCES:
        raise ConfigError(
            f"socioeconomics.source = {panel.source!r} is not one of "
            f"{', '.join(SOCIOECONOMICS_SOURCES)}"
        )
    if not panel.income:
        raise ConfigError("socioeconomics.income names no variable")
    if panel.fill not in INCOME_FILLS:
        raise ConfigError(
            f"socioeconomics.fill = {panel.fill!r} is not one of {', '.join(INCOME_FILLS)}"
        )
    if panel.vsl_over_income <= 0:
        raise ConfigError("socioeconomics.vsl_over_income must be positive")
    if panel.land_2000 not in LANDS_2000:
        raise ConfigError(
            f"socioeconomics.land_2000 = {panel.land_2000!r} is not one of {', '.join(LANDS_2000)}"
        )
    if panel.land_2000 != "store" and panel.source != "panel":
        raise ConfigError(
            f"socioeconomics.land_2000 = {panel.land_2000!r} scales land values by a "
            'panel\'s income, and source is not "panel"'
        )
    try:
        deflator.factor(panel.dollar_year, dollars.store_year)
    except ValueError as e:
        raise ConfigError(f"socioeconomics.dollar_year: {e}") from None


def _check_slurm(slurm):
    if not slurm.account or not slurm.partitions:
        raise ConfigError("site.slurm: account and partitions must not be empty")
    if slurm.rounds < 1:
        raise ConfigError("site.slurm: rounds must be positive")
    for name, part in slurm.partitions.items():
        where = f"site.slurm.partitions.{name}"
        if not part.qos or min(part.nodes, part.node_cores, part.hours) < 1 or part.jobs < 0:
            raise ConfigError(
                f"{where}: qos must not be empty, nodes, node_cores and hours must be "
                "positive, and jobs not negative"
            )
        if not MEMORY.fullmatch(part.node_mem):
            raise ConfigError(f"{where}.node_mem = {part.node_mem!r} is not like 250G")
    tables = {"jobs": slurm.jobs, **{f"projects.{p}": t for p, t in slurm.projects.items()}}
    for table, jobs in tables.items():
        for kind, job in jobs.items():
            where = f"site.slurm.{table}.{kind}"
            if min(job.task_seconds, job.shards, job.cpus) < 1:
                raise ConfigError(f"{where}: task_seconds, shards and cpus must be positive")
            if not MEMORY.fullmatch(job.mem):
                raise ConfigError(f"{where}.mem = {job.mem!r} is not like 4G or 500M")
            if job.task_mem is not None and not MEMORY.fullmatch(job.task_mem):
                raise ConfigError(f"{where}.task_mem = {job.task_mem!r} is not like 4G or 500M")


def _stages(config_dir, project, stages, engine):
    """The project whose stages run for `project`: itself, or the one its file names
    under `stages`, a project with stages of its own. The engine's file names it among
    the projects whose stages call its pyCIAM."""
    if stages != project and _read(config_dir / "projects", stages).get("stages", stages) != stages:
        raise ConfigError(f"projects/{project}.toml: {stages} runs the stages of another project")
    directory = config_dir / "engines"
    if not (directory / f"{engine}.toml").is_file():
        raise ConfigError(f"engine {engine!r} has no file in {directory}")
    if stages not in _read(directory, engine).get("projects", ()):
        raise ConfigError(f"engines/{engine}.toml: the stages of {stages} do not run with it")
    return stages


def _scenarios(texts, project, config_dir):
    if not isinstance(texts, list) or not texts:
        raise ConfigError("scenarios: expected a non-empty list of names or ids")
    names = registry.load_names(config_dir / "scenarios.toml")
    unique = {}
    for text in texts:
        if not isinstance(text, str):
            raise ConfigError(f"scenarios: {text!r} is not a name or id")
        try:
            scenario = registry.parse(text, project, names)
        except registry.ScenarioError as e:
            raise ConfigError(f"scenarios: {e}") from None
        unsupported = scenario.unsupported()
        if unsupported:
            raise ConfigError(
                f"scenarios: the stages do not support {text} ({', '.join(unsupported)})"
            )
        unique[scenario.id] = scenario
    return [unique[k] for k in sorted(unique)]


def _read(directory, name):
    path = directory / f"{name}.toml"
    if not path.is_file():
        known = sorted(p.stem for p in directory.glob("*.toml"))
        raise ConfigError(f"no {directory.name}/{name}.toml; known: {', '.join(known) or 'none'}")
    try:
        return tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def _merge(base, layer):
    for key, value in layer.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = copy.deepcopy(value)


def _override(merged, text):
    """Apply one KEY=VALUE override; VALUE is read as TOML, else as a string."""
    dotted, sep, raw = text.partition("=")
    if not sep:
        raise ConfigError(f"override {text!r} is not KEY=VALUE")
    keys = dotted.strip().split(".")
    table = merged
    for i, key in enumerate(keys):
        if not isinstance(table, dict) or key not in table:
            raise ConfigError(
                f"override {dotted}: the config files set no {'.'.join(keys[: i + 1])}"
            )
        if i < len(keys) - 1:
            table = table[key]
    try:
        value = tomllib.loads(f"v = {raw.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        value = raw.strip()
    table[keys[-1]] = value


def _build(cls, data, where):
    if not isinstance(data, dict):
        raise ConfigError(f"{where or 'config'}: expected a table")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ConfigError(f"{where or 'config'}: unknown keys {', '.join(unknown)}")
    hints = typing.get_type_hints(cls)
    values = {}
    for f in dataclasses.fields(cls):
        key = f"{where}.{f.name}" if where else f.name
        if f.name in data:
            values[f.name] = _convert(hints[f.name], data[f.name], key)
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{key}: missing")
    return cls(**values)


def _convert(tp, value, where):
    if dataclasses.is_dataclass(tp):
        if isinstance(value, tp):
            return value
        return _build(tp, value, where)
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is types.UnionType:
        (tp,) = (a for a in args if a is not type(None))
        return None if value is None else _convert(tp, value, where)
    if origin is tuple:
        if not isinstance(value, list):
            raise ConfigError(f"{where}: expected a list")
        if len(args) == 2 and args[1] is Ellipsis:
            args = (args[0],) * len(value)
        elif len(value) != len(args):
            raise ConfigError(f"{where}: expected {len(args)} values, got {len(value)}")
        return tuple(
            _convert(t, v, f"{where}[{i}]")
            for i, (t, v) in enumerate(zip(args, value, strict=True))
        )
    if origin is collections.abc.Mapping:
        if not isinstance(value, dict):
            raise ConfigError(f"{where}: expected a table")
        return MappingProxyType({k: _convert(args[1], v, f"{where}.{k}") for k, v in value.items()})
    if tp is Any:
        return value
    if tp is int and (not isinstance(value, int) or isinstance(value, bool)):
        raise ConfigError(f"{where}: expected an integer, got {value!r}")
    if tp is str and not isinstance(value, str):
        raise ConfigError(f"{where}: expected a string, got {value!r}")
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    return value


def _plain(obj, hashing=False):
    """JSON-ready copy: dataclasses and mappings as dicts, tuples as lists. For the hash,
    without the later fields that are at their default."""
    if isinstance(obj, registry.Scenario):
        return obj.id
    if dataclasses.is_dataclass(obj):
        return {
            f.name: _plain(getattr(obj, f.name), hashing)
            for f in dataclasses.fields(obj)
            if not (hashing and f.metadata.get("later") and getattr(obj, f.name) == f.default)
        }
    if isinstance(obj, collections.abc.Mapping):
        return {k: _plain(v, hashing) for k, v in obj.items()}
    if isinstance(obj, tuple | list):
        return [_plain(v, hashing) for v in obj]
    return obj
