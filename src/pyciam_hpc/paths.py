"""Every path a run reads and writes, from its config and run id."""

import collections
import collections.abc
import dataclasses
import getpass
import os
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from pyciam_hpc.config import ConfigError

STAGES = {
    1: "slr",
    2: "inputs",
    3: "refa",
    4: "calc",
    5: "optimize",
    6: "aggregate",
    7: "percapita",
}

# the gadmid and coastal-gadmid views of each final store
FINAL_VIEWS = ("gadmid", "gadmid_coastal")

# The stores each kind of step writes, by the names the plan gives them; adapt writes
# one for each of its scenarios, under the scenario's id.
STEP_WRITES = {
    "slr": ("slr",),
    "slr-ncc": ("slr",),
    "binmap": ("binmap",),
    "socioeconomics": ("sliiders_ir",),
    "sliiders": ("ir",),
    "sliiders-seg": ("seg",),
    "refa": ("refa",),
    "calc": ("costs",),
    "optimize": ("costs",),
    "adapt": None,
    "aggregate": ("final", *FINAL_VIEWS),
    "percapita": ("percapita",),
    "combine": ("combined",),
    "gmsl": ("gmsl",),
}

PLACEHOLDER = re.compile(r"\{(\w+)\}")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class Step:
    """One unit of a stage: the stores it reads and the stores it writes.

    An existing step does not run: its writes are results that exist already.
    """

    stage: int
    name: str
    reads: MappingProxyType
    writes: MappingProxyType
    existing: bool = False

    @property
    def kind(self):
        return self.name.partition(":")[0]

    @property
    def key(self):
        """What follows the kind in the name: an income or refA key, or a scenario id."""
        return self.name.partition(":")[2]


def fill(template, values, where):
    def sub(match):
        key = match.group(1)
        if key not in values:
            raise ConfigError(f"{where}: unknown placeholder {{{key}}} in {template}")
        return str(values[key])

    return PLACEHOLDER.sub(sub, template)


def _path(text, where):
    path = Path(os.path.normpath(os.path.expanduser(text)))
    if not path.is_absolute():
        raise ConfigError(f"{where} is not an absolute path: {text}")
    return path


def expand_roots(roots):
    """Absolute root paths; a root may name {user} and any other root."""
    templates = dataclasses.asdict(roots)
    known = {"user", *templates}
    for name, template in templates.items():
        unknown = set(PLACEHOLDER.findall(template)) - known
        if unknown:
            raise ConfigError(f"site.roots.{name}: unknown placeholder {{{unknown.pop()}}}")
    values = {"user": getpass.getuser()}
    pending = dict(templates)
    while pending:
        ready = {
            name: template
            for name, template in pending.items()
            if set(PLACEHOLDER.findall(template)) <= values.keys()
        }
        if not ready:
            raise ConfigError(f"site.roots: {', '.join(sorted(pending))} refer to each other")
        for name, template in ready.items():
            values[name] = fill(template, values, f"site.roots.{name}")
            del pending[name]
    return {name: _path(values[name], f"site.roots.{name}") for name in templates}


def wanted(plan):
    """The names of the steps a run has to make: those of its last stage and, back from
    them, the steps that write what each reads. An existing result reads nothing, so no
    step is made for it alone."""
    wanted, writers = set(), collections.defaultdict(list)
    for step in plan:
        for path in step.writes.values():
            writers[path].append(step)
    last = max(step.stage for step in plan)
    queue = [step for step in plan if step.stage == last and not step.existing]
    order = {step.name: i for i, step in enumerate(plan)}
    while queue:
        step = queue.pop()
        if step.name in wanted:
            continue
        wanted.add(step.name)
        for path in step.reads.values():
            # stage 5 reads the store it writes, which stage 4 wrote before
            queue += [
                other
                for other in writers.get(path, ())
                if not other.existing and order[other.name] < order[step.name]
            ]
    return wanted


class RunPaths:
    """Where one run keeps its stores, each named by what decides its contents so
    that scenarios share what they can."""

    def __init__(self, config, run_id):
        if not RUN_ID.fullmatch(run_id):
            raise ConfigError(f"run id {run_id!r}: letters, digits, '.', '_' and '-' only")
        self.config = config
        self.roots = expand_roots(config.site.roots)
        values = {name: str(path) for name, path in self.roots.items()}
        self.read_only = tuple(
            _path(fill(t, values, "site.read_only"), "site.read_only")
            for t in config.site.read_only
        )
        self.run = self.roots["work"] / config.project / run_id
        self.outputs = self.roots["outputs"] / config.project / run_id
        self.existing = self._existing_results(values)
        self.check_writable(self.run)
        self.check_writable(self.outputs)

    def _existing_results(self, values):
        """{step name: {write name: path}} from the config's existing table."""
        out = {}
        for step, value in self.config.existing.items():
            where = f"existing.{step}"
            kind = step.partition(":")[0]
            if kind not in STEP_WRITES:
                raise ConfigError(f"{where}: not a step name; kinds are {', '.join(STEP_WRITES)}")
            # by default one store per step, under the name of the kind's only write
            names = STEP_WRITES[kind] or (step.partition(":")[2],)
            if kind == "aggregate" and self.config.trajectories:
                # the finals of a project with trajectories have no views
                names = ("final",)
            if isinstance(value, str) and len(names) == 1:
                value = {names[0]: value}
            if not isinstance(value, collections.abc.Mapping) or (
                STEP_WRITES[kind] and set(value) != set(names)
            ):
                raise ConfigError(f"{where}: expected a path for each of {', '.join(names)}")
            out[step] = {
                name: _path(fill(str(text), values, where), where) for name, text in value.items()
            }
        return out

    def _existing(self, step, name):
        return self.existing.get(step, {}).get(name)

    def check_writable(self, path):
        """Refuse a write outside the work and outputs roots or under a read-only path."""
        path = _path(str(path), "a write")
        for step, results in self.existing.items():
            if any(path.is_relative_to(result) for result in results.values()):
                raise ConfigError(f"{path} is the existing result of {step}, which is not written")
        if not any(path.is_relative_to(self.roots[r]) for r in ("work", "outputs")):
            raise ConfigError(f"{path} is outside the work and outputs roots")
        for read_only in self.read_only:
            if path.is_relative_to(read_only):
                raise ConfigError(f"{path} is under {read_only}, which is read-only")
        return path

    def input(self, name, **fields):
        template = self.config.inputs.get(name)
        if template is None:
            raise ConfigError(f"inputs.{name} is not set")
        values = {**{k: str(v) for k, v in self.roots.items()}, **fields}
        return _path(fill(template, values, f"inputs.{name}"), f"inputs.{name}")

    @property
    def manifest(self):
        return self.run / "manifest.json"

    @property
    def records(self):
        return self.run / "records"

    @property
    def logs(self):
        return self.run / "logs"

    @property
    def slurm(self):
        return self.run / "slurm"

    @property
    def stores(self):
        return self.run / "stores"

    def slr(self, climate):
        """Stage 1: local climate is the base store; global climate is derived from it."""
        step = "slr" if climate == "local" else f"slr:climate-{climate}"
        return self._existing(step, "slr") or self.stores / "slr" / f"climate-{climate}.zarr"

    @property
    def sliiders_ir(self):
        """The store stage 2 reads: the input, or the one built from a panel."""
        if not self.config.from_panel:
            return self.input("sliiders_ir")
        return (
            self._existing("socioeconomics", "sliiders_ir")
            or self.stores / "socioeconomics" / "sliiders-ir.zarr"
        )

    def ir_store(self, scenario):
        return self._ir_store(scenario.base.income_key)

    def seg_store(self, scenario):
        return self._seg_store(scenario.refa_key)

    def refa(self, scenario):
        return self._refa(scenario.refa_key)

    @property
    def binmap(self):
        """The GMSL bin map that selects a run's trajectories."""
        return self._existing("binmap", "binmap") or self.stores / "slr" / "binmap.zarr"

    def adapted(self, scenario):
        """Stages 4 and 5 in one step: the costs of the cases the finals keep."""
        return (
            self._existing(f"adapt:{scenario.base.id}", scenario.id)
            or self.stores / "runs" / scenario.id / "costs.zarr"
        )

    def physical(self, scenario):
        """What the costs of the chosen case price: deaths, people, capital, areas."""
        return self.stores / "runs" / scenario.id / "physical.zarr"

    def found(self, scenario):
        """By impact region, what the costs of the chosen case price: beside the final,
        an existing one included."""
        final = self.final(scenario)
        return final.with_name(final.name.removesuffix(".zarr") + "_physical.zarr")

    def every_case(self, scenario):
        """The costs of every case and cost type, for the segments a run keeps them for."""
        return self.stores / "runs" / scenario.base.id / "every-case.zarr"

    def costs_by_case(self, scenario):
        """Stages 4 and 5 write one store; an existing optimize result stands for both."""
        return (
            self._existing(f"optimize:{scenario.id}", "costs")
            or self._existing(f"calc:{scenario.id}", "costs")
            or self.stores / "runs" / scenario.id / "costs-by-case.zarr"
        )

    def final(self, scenario, view=None):
        if view is not None and view not in FINAL_VIEWS:
            raise ValueError(f"view {view!r} is not one of {', '.join(FINAL_VIEWS)}")
        return self._existing(f"aggregate:{scenario.id}", view or "final") or self.outputs / (
            f"{scenario.id}_{view}.zarr" if view else f"{scenario.id}.zarr"
        )

    def percapita(self, scenario):
        return (
            self._existing(f"percapita:{scenario.id}", "percapita")
            or self.outputs / f"{scenario.id}_percapita.zarr"
        )

    def found_by_bin(self, scenario):
        """What the costs of the chosen case price, by GMSL bin as the per-capita results."""
        return self.outputs / f"{scenario.id}_physical_bins.zarr"

    @property
    def combined(self):
        """The per-capita results of every scenario of the run."""
        return self._existing("combine", "combined") or self.outputs / "percapita.zarr"

    @property
    def gmsl(self):
        """The global mean sea level of the bins the per-capita results are by."""
        return self._existing("gmsl", "gmsl") or self.outputs / "gmsl.zarr"

    def _ir_store(self, key):
        return self._existing(f"sliiders:{key}", "ir") or self.stores / "sliiders" / f"{key}.zarr"

    def _seg_store(self, key):
        return (
            self._existing(f"sliiders-seg:{key}", "seg")
            or self.stores / "sliiders-seg" / f"{key}.zarr"
        )

    def _refa(self, key):
        return self._existing(f"refa:{key}", "refa") or self.stores / "refa" / f"{key}.zarr"

    def _people(self, name):
        """The input with population by impact region: the panel when income and
        population are its, else the one of this name."""
        return "panel" if self.config.from_panel else name

    def plan(self):
        """The steps of stages 1 to 6 for the config's scenarios, in order."""
        scenarios = self.config.scenarios
        steps = {}

        def add(stage, name, reads, writes, existing=None):
            existing = name in self.existing if existing is None else existing
            if existing:
                reads = {}
            else:
                for path in writes.values():
                    self.check_writable(path)
            steps.setdefault(
                name, Step(stage, name, MappingProxyType(reads), MappingProxyType(writes), existing)
            )

        def given(name):
            """An input's path, or None when the project does not set it: the step that
            reads it is refused when it runs, so a plan can be made without it."""
            return self.input(name) if name in self.config.inputs else None

        # a project that gives the store of SSP samples builds its SLR store from it
        reads = {}
        if "slr_samples" in self.config.inputs:
            reads = {"samples": self.input("slr_samples"), "sliiders_ir": given("sliiders_ir")}
        add(1, "slr", reads, {"slr": self.slr("local")})
        if reads and "slr" not in self.existing:
            # the same store gets the sea level without climate change
            reads = {"slr": self.slr("local"), "no_vlm": given("slr_no_vlm")}
            add(1, "slr-ncc", reads, {"slr": self.slr("local")})
        if self.config.trajectories:
            add(1, "binmap", {}, {"binmap": self.binmap})
        if any(s.climate == "global" for s in scenarios):
            add(1, "slr:climate-global", {"slr": self.slr("local")}, {"slr": self.slr("global")})

        if self.config.from_panel:
            reads = {
                "sliiders_ir": self.input("sliiders_ir"),
                "panel": given("panel"),
                "region_names": given("region_names"),
            }
            add(2, "socioeconomics", reads, {"sliiders_ir": self.sliiders_ir})

        # the income stores the scenarios read, plus the ones their refA collapses
        # from (local income when shared)
        incomes = {s.base.income_key for s in scenarios} | {s.refa_key for s in scenarios}
        for key in sorted(incomes):
            reads = {"sliiders_ir": self.sliiders_ir}
            if key.endswith("weights-national_pop_ssp2_iiasa_2010"):
                reads["national_population"] = given(self._people("national_population"))
            add(2, f"sliiders:{key}", reads, {"ir": self._ir_store(key)})
        for key in sorted({s.refa_key for s in scenarios}):
            add(
                2, f"sliiders-seg:{key}", {"ir": self._ir_store(key)}, {"seg": self._seg_store(key)}
            )
        for key in sorted({s.refa_key for s in scenarios}):
            # refA is optimised under no climate change, the same in both SLR stores
            reads = {
                "seg": self._seg_store(key),
                "slr": self.slr("local"),
                "surge_lookup": self.input("surge_lookup_seg"),
            }
            add(3, f"refa:{key}", reads, {"refa": self._refa(key)})

        if self.config.trajectories:
            self._trajectory_steps(add, given, scenarios)
            return list(steps.values())

        for s in scenarios:
            reads = {
                "ir": self.ir_store(s),
                "slr": self.slr(s.climate),
                "refa": self.refa(s),
                "surge_lookup": self.input("surge_lookup_seg_ir"),
            }
            existing = any(f"{kind}:{s.id}" in self.existing for kind in ("calc", "optimize"))
            add(4, f"calc:{s.id}", reads, {"costs": self.costs_by_case(s)}, existing)
        for s in scenarios:
            add(
                5,
                f"optimize:{s.id}",
                {"costs": self.costs_by_case(s), "ir": self.ir_store(s)},
                {"costs": self.costs_by_case(s)},
            )
        for s in scenarios:
            reads = {
                "costs": self.costs_by_case(s),
                "ir": self.ir_store(s),
                "coastal_gadmids": given("coastal_gadmids"),
            }
            writes = {"final": self.final(s)}
            writes |= {view: self.final(s, view) for view in FINAL_VIEWS}
            add(6, f"aggregate:{s.id}", reads, writes)
        return list(steps.values())

    def _trajectory_steps(self, add, given, scenarios):
        """Stage 4 on, for a project whose trajectories a bin map selects."""
        # a step computes the costs by case once, for every scenario that starts from them
        passes = {}
        for s in scenarios:
            passes.setdefault(s.base, []).append(s)
        for base, variants in passes.items():
            reads = {
                "ir": self.ir_store(base),
                "slr": self.slr(base.climate),
                "refa": self.refa(base),
                "surge_lookup": self.input("surge_lookup_seg_ir"),
                "binmap": self.binmap,
            }
            writes = {s.id: self.adapted(s) for s in variants}
            if self.config.output.physical:
                writes |= {f"physical:{s.id}": self.physical(s) for s in variants}
            if self.config.debug and self.config.debug.segments:
                writes["every-case"] = self.every_case(base)
            add(4, f"adapt:{base.id}", reads, writes)
        for s in scenarios:
            reads = {"costs": self.adapted(s), "ir": self.ir_store(s)}
            writes = {"final": self.final(s)}
            if self.config.output.physical:
                reads["physical"], writes["physical"] = self.physical(s), self.found(s)
            add(6, f"aggregate:{s.id}", reads, writes)
        for s in scenarios:
            reads = {
                "final": self.final(s),
                "binmap": self.binmap,
                "population": given(self._people("population")),
                "region_names": given("region_names"),
            }
            writes = {"percapita": self.percapita(s)}
            if self.config.output.physical:
                reads["physical"], writes["physical"] = self.found(s), self.found_by_bin(s)
            add(7, f"percapita:{s.id}", reads, writes)
        add(7, "combine", {s.id: self.percapita(s) for s in scenarios}, {"combined": self.combined})
        reads = {"binmap": self.binmap, "percapita": self.combined}
        add(7, "gmsl", reads, {"gmsl": self.gmsl})

    def step(self, name):
        """The step of the plan with this name."""
        steps = {step.name: step for step in self.plan()}
        if name not in steps:
            raise ConfigError(f"{name} is not a step of this run; steps: {', '.join(steps)}")
        return steps[name]
