"""Stages 4 and 5 of regional-scc, in one step: the costs of every adaptation
case, the least-cost case of each segment, and of the costs the two cases the finals keep.

Every case's costs in every model year are too many to store, and the least-cost case is
that of a whole segment, summed over its regions. So a task takes a whole segment and a
chunk of trajectories, holds the cases while it decides, and writes the costs without
adaptation and of the least-cost case, summed over cost types.

While it holds them, a task also writes the scenarios that start from the same costs by
case: each multiplies some cost types by a factor of its own and decides again.
"""

from functools import cached_property

import numpy as np
import xarray as xr

from pyciam_hpc import probe, registry, stages, trajectories, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.stages import physical
from pyciam_hpc.stages.slr import LAND_MOTION, SEA_LEVEL
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("regional-scc",)

NO_ADAPTATION = "noAdaptation"
# what pyCIAM takes off the NPV of no adaptation, so that a tie goes to it
EPS = 1
# a task keeps the inputs of this many regions between its batches; a longer segment
# reads them again for each batch
KEPT_INPUTS = 32
STORM = ("stormCapital", "stormPopulation")
RHO_YEARS = slice(2000, 2014)


class AsComputed:
    """The costs as pyCIAM computed them, read the way its own runs read them back:
    costs and NPV in float32, the cost types and the regions added one after another."""

    def totals(self, costs, npv, region):
        total = costs[:, 0].copy()
        for k in range(1, costs.shape[1]):
            total += costs[:, k]
        return total, npv

    def quantities(self, found, region):
        return found

    def least_cost(self, npv):
        """From the NPV of a segment's regions, (region, case, ...): added one region
        after another in float32, in the order of the IR store, with no adaptation
        taking a tie. Cases a float32 unit apart fall to the order of the sum."""
        total = stages.in_turn(npv, axis=0)
        total[0] -= np.float32(EPS)
        return total.argmin(axis=0)


class Rescaled:
    """Some cost types times a factor of the region, year, SSP and IAM, and the case
    decided again: the float32 costs and NPV are taken up in float64 from there."""

    def __init__(self, types, factor, discount):
        # positions among the cost types; factor(region) by (year, ssp, iam); by year
        self.types, self.factor, self.discount = types, factor, discount

    def totals(self, costs, npv, region):
        factor = self.factor(region)[None, :, None]
        part = costs[:, self.types[0]].copy()
        for k in self.types[1:]:
            part += costs[:, k]
        discount = self.discount[None, :, None, None, None]
        npv = npv + ((part * (factor - 1)) * discount).sum(axis=1)
        total = np.zeros(part.shape, "float64")
        for k in range(costs.shape[1]):
            total += costs[:, k] * factor if k in self.types else costs[:, k]
        return total.astype("float32"), npv

    def quantities(self, found, region):
        """What the rescaled cost types price, times the same factor."""
        from pyCIAM.constants import COSTTYPES

        scaled = {physical.OF_STORMS.get(COSTTYPES[k]) for k in self.types}
        factor = self.factor(region)[None]
        return {name: v * factor if name in scaled else v for name, v in found.items()}

    def least_cost(self, npv):
        total = npv.sum(axis=0)
        total[0] -= EPS
        return total.argmin(axis=0)


class Adapt(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.seg_var, self.mc_dim = config.grid.seg_var, config.grid.mc_dim
        writes = dict(step.writes)
        # for the segments a run names, what a task otherwise drops once it has decided
        self.every_case = writes.pop("every-case", None)
        # the physical quantities of each scenario's chosen case, when a run stores them
        self.physical = {
            registry.from_id(name.partition(":")[2]): writes.pop(name)
            for name in [n for n in writes if n.startswith("physical:")]
        }
        self.stores = {registry.from_id(name): store for name, store in writes.items()}

    @cached_property
    def econ(self):
        return xr.open_zarr(str(self.step.reads["ir"]), chunks=None)

    @cached_property
    def layout(self):
        """The seg_ir of the run, in the IR store's order, and where each segment starts
        among them: the store keeps the regions of a segment together."""
        regions = zarrio.strings(self.econ[self.seg_var].values)
        segs = zarrio.strings(self.econ.seg.values)
        subset = self.config.subset.segments
        if subset:
            missing = sorted(set(subset) - set(segs))
            if missing:
                raise ConfigError(f"subset.segments: {', '.join(missing[:3])} not in the IR store")
            keep = np.isin(segs, subset)
            regions, segs = regions[keep], segs[keep]
        starts = [0, *(np.flatnonzero(segs[1:] != segs[:-1]) + 1).tolist()]
        if len(set(segs[starts])) != len(starts):
            raise stages.StepError("the IR store does not keep the regions of a segment together")
        return regions, segs, starts

    @cached_property
    def trajectories(self):
        ncc = f"ncc_{self.config.slr.name}"
        subset = self.config.subset
        return trajectories.from_binmap(
            self.step.reads["binmap"], ncc, self.mc_dim, subset.years, subset.batches
        )

    @cached_property
    def years(self):
        return np.asarray(self.config.output.years)

    @cached_property
    def read(self):
        """(year, trajectory): the years of each trajectory a run that keeps those of
        the bins stores, the others null. None when it keeps them all."""
        if self.config.trajectories.keep == "all":
            return None
        return trajectories.read(
            self.step.reads["binmap"],
            self.trajectories,
            f"ncc_{self.config.slr.name}",
            self.mc_dim,
            self.years,
            self.config.subset.years,
            self.config.subset.batches,
        )

    @cached_property
    def whole(self):
        """The seg_ir of the impact regions a run keeps every year of."""
        names = self.config.trajectories.whole
        owner = zarrio.strings(self.econ[self.config.grid.agg_var].values)
        seg_irs = zarrio.strings(self.econ[self.seg_var].values)
        mine = np.isin(seg_irs, self.layout[0])
        missing = sorted(set(names) - set(owner[mine]))
        if missing:
            raise ConfigError(f"trajectories.whole: {', '.join(missing[:3])} not in the run")
        return frozenset(seg_irs[mine & np.isin(owner, names)].tolist())

    def _chunks(self):
        return {self.seg_var: 1, "scen_mc": self.config.trajectories.chunk}

    def _compressor(self):
        return None if self.read is None else zarrio.SPARSE

    def templates(self):
        regions, _, _ = self.layout
        coords = {
            self.seg_var: regions,
            "case": [NO_ADAPTATION, "optimalfixed"],
            "year": self.years,
            "scen_mc": trajectories.names(self.trajectories),
            **{d: self.econ[d].values for d in ("ssp", "iam")},
        }
        costs = tuple(coords)
        ds = zarrio.template(
            coords,
            self._chunks(),
            {
                "costs": (costs, "float32"),
                "optimal_case": (tuple(d for d in costs if d not in ("case", "year")), "uint8"),
            },
            self._compressor(),
        )
        ds = ds.assign_coords(
            scenario=("scen_mc", zarrio.strings(self.trajectories.get_level_values("scenario"))),
            **{self.mc_dim: ("scen_mc", self.trajectories.get_level_values(self.mc_dim).values)},
        )
        templates = dict.fromkeys(self.stores.values(), ds)
        if self.physical:
            inner = {d: v for d, v in coords.items() if d != "case"}
            names = self.config.output.physical
            found = zarrio.template(
                inner,
                self._chunks(),
                {name: (tuple(inner), "float32") for name in names},
                self._compressor(),
            )
            for name in names:
                found[name].attrs["units"] = physical.UNITS[name]
            found = found.assign_coords({c: ds[c] for c in ds.coords if c not in ds.dims})
            templates |= dict.fromkeys(self.physical.values(), found)
        if self.every_case:
            templates[self.every_case] = self._every_case_template(coords)
        return templates

    @cached_property
    def kept_whole(self):
        """The segments whose costs of every case are kept, which the run must hold."""
        if not self.every_case:
            return frozenset()
        names = self.config.debug.segments
        missing = sorted(set(names) - set(self.layout[1]))
        if missing:
            raise ConfigError(f"debug.segments: {', '.join(missing[:3])} not in the run")
        return frozenset(names)

    def _every_case_template(self, coords):
        from pyCIAM.constants import COSTTYPES, SOLVCASES

        regions, segs, _ = self.layout
        coords = {
            self.seg_var: regions[np.isin(segs, sorted(self.kept_whole))],
            "case": SOLVCASES,
            "costtype": COSTTYPES,
            "year": self.model_years,
            **{d: coords[d] for d in ("scen_mc", "ssp", "iam")},
        }
        costs = tuple(coords)
        return zarrio.template(
            coords,
            self._chunks(),
            {
                "costs": (costs, "float32"),
                "npv": (tuple(d for d in costs if d not in ("costtype", "year")), "float32"),
            },
        )

    def grid(self):
        regions, _, starts = self.layout
        sizes = {self.seg_var: len(regions), "scen_mc": len(self.trajectories)}
        tasks = {self.seg_var: starts, "scen_mc": self.config.trajectories.chunk}
        return TaskGrid(sizes, self._chunks(), tasks, column=self.seg_var)

    def targets(self):
        costs = [
            stages.Target(store, name)
            for store in self.stores.values()
            for name in ("costs", "optimal_case")
        ]
        found = [
            stages.Target(store, name)
            for store in self.physical.values()
            for name in self.config.output.physical
        ]
        return costs + found

    def weight(self, task):
        """A task's regions by its trajectories, in thousands: its time follows both."""
        regions, pairs = task.region[self.seg_var], task.region["scen_mc"]
        return (regions.stop - regions.start) * (pairs.stop - pairs.start) / 1000

    def size(self, task):
        """A task's regions: it holds the costs of each until it writes them."""
        regions = task.region[self.seg_var]
        return regions.stop - regions.start

    def _variant(self, scenario, discount):
        """How a scenario of the step reads the costs by case."""
        from pyCIAM.constants import COSTTYPES

        if scenario.method != "rescale":
            return AsComputed()
        # storm costs as if each country's rho had stayed at its 2000-2014 mean
        rho = self.econ.rho.sel(year=slice(RHO_YEARS.start, None)).load()
        country = self.econ.seg_country.load()
        years = self.model_years

        def factor(region):
            mine = rho.sel(country=country.sel({self.seg_var: region}).item())
            ratio = (1 - mine.sel(year=RHO_YEARS).mean("year")) / (1 - mine.sel(year=years))
            return ratio.transpose("year", "ssp", "iam").values

        return Rescaled([COSTTYPES.index(t) for t in STORM], factor, discount)

    @cached_property
    def model_years(self):
        params = self.config.params
        last = int(self.econ.year.max())
        return np.arange(params["model_start"], last + 1)

    def _check_refa(self, segment):
        """Refuse a segment whose refA is not written: it would read as no adaptation."""
        refa = self.step.reads["refa"]
        segs = xr.open_zarr(str(refa), chunks=None).indexes["seg"]
        i = segs.get_indexer([segment])[0]
        if i < 0:
            raise stages.StepError(f"refA has no {segment}")
        if probe.absent(probe.read_array(refa, "refA"), {"seg": slice(i, i + 1)}):
            raise stages.StepError(f"refA is not written for {segment}")

    @cached_property
    def sea_level(self):
        """The SLR store, once both its variables are whole."""
        stages.whole(self.step.reads["slr"], SEA_LEVEL, LAND_MOTION)
        return self.step.reads["slr"]

    def _inputs(self, region, pairs):
        """What pyCIAM computes one region from, for the trajectories of a task: the
        steps of its calc_all_cases, up to the costs."""
        from pyCIAM.io import load_ciam_inputs

        inputs, sea, surge = load_ciam_inputs(
            str(self.step.reads["ir"]),
            [str(self.sea_level)],
            stages.params(self.config),
            selectors={self.seg_var: [region]},
            slr_names=[self.config.slr.name],
            seg_var=self.seg_var,
            surge_lookup_store=str(self.step.reads["surge_lookup"]),
            mc_dim=self.mc_dim,
            scen_mc_filter=pairs,
            quantiles=None,
            storage_options=None,
        )
        names = trajectories.names(pairs)
        if list(sea.scen_mc.values) != names:
            raise stages.StepError(f"pyCIAM gave the trajectories of {region} in another order")
        if not bool(inputs.notnull().all().to_array("variable").all()) or sea.isnull().any():
            raise stages.StepError(f"nulls in the inputs or the sea level of {region}")
        segment = self.econ.seg.sel({self.seg_var: [region]}).values
        refa = xr.open_zarr(str(self.step.reads["refa"]), chunks=None).refA.sel(seg=segment)
        refa["seg"] = inputs["seg"].values
        return inputs, sea, surge, refa

    def _costs(self, loaded, batch):
        """Costs by case and cost type and NPV by case of one region for a batch of the
        task's trajectories, as float32: pyCIAM's own runs stored them so, and decided on
        what they read back."""
        from pyCIAM.constants import COSTTYPES, SOLVCASES
        from pyCIAM.run import calc_costs

        inputs, sea, surge, refa = loaded
        slices = self.config.trajectories.elev_slices or None
        costs = calc_costs(
            inputs,
            sea.isel(scen_mc=batch),
            surge_lookup=surge,
            elev_chunksize=slices,
            min_R_noadapt=refa,
        )
        npv = (costs.sum("costtype") * inputs.dfact).sel(year=slice(inputs.npv_start, None))
        npv = npv.sum("year").sel(case=SOLVCASES)
        costs = costs.sel(case=SOLVCASES, costtype=COSTTYPES)
        if list(costs.year.values) != list(self.model_years):
            raise stages.StepError("pyCIAM's years are not the model years of the IR store")
        order = ("scen_mc", "ssp", "iam")
        costs = costs.squeeze("seg", drop=True).transpose("case", "costtype", "year", *order)
        npv = npv.squeeze("seg", drop=True).transpose("case", *order)
        if costs.isnull().any() or npv.isnull().any():
            raise stages.StepError("pyCIAM gave null costs")
        return costs.values.astype("float32"), npv.values.astype("float32")

    def run(self, task):
        from pyCIAM.constants import SOLVCASES

        if SOLVCASES[0] != NO_ADAPTATION:
            raise stages.StepError("pyCIAM's first case is not noAdaptation")
        regions, segs, _ = self.layout
        span = task.region[self.seg_var]
        mine = regions[span]
        pairs = self.trajectories[task.region["scen_mc"]]
        self._check_refa(segs[span][0])
        keep = len(mine) <= KEPT_INPUTS
        loaded = {region: self._inputs(region, pairs) for region in mine} if keep else {}
        first = loaded[mine[0]] if keep else self._inputs(mine[0], pairs)
        discount = first[0].dfact.sel(year=self.model_years).values
        variants = {s: self._variant(s, discount) for s in self.stores}
        kept = np.flatnonzero(np.isin(self.model_years, self.years))
        if len(kept) != len(self.years):
            raise ConfigError("output.years has years the model does not run")
        size = self.config.trajectories.batch
        shape = (len(pairs), self.econ.sizes["ssp"], self.econ.sizes["iam"])
        costs = {s: np.empty((len(mine), 2, len(kept), *shape), "float32") for s in variants}
        optimal = {s: np.empty(shape, "uint8") for s in variants}
        whole = segs[span][0] in self.kept_whole
        every = []
        # by scenario and region, the quantities of each batch
        found = {s: [[] for _ in mine] for s in self.physical}
        exposed = {}
        # (trajectory, year) of the task that a run keeps, when it does not keep them all
        mask = None if self.read is None else self.read[:, task.region["scen_mc"]].T
        for start in range(0, len(pairs), size):
            batch = slice(start, min(start + size, len(pairs)))
            parts, shown = [], []
            for region in mine:
                held = loaded.get(region) or self._inputs(region, pairs)
                parts.append(self._costs(held, batch))
                if self.physical:
                    if region not in exposed:
                        exposed[region] = physical.Exposure(held[0], held[2])
                    level = held[1].isel(seg=0, drop=True).transpose("scen_mc", "year").values
                    shown.append((exposed[region], level[batch], held[3].values.item()))
                    if not keep:
                        del exposed[region]
            if whole:
                every.append(parts)
            for scenario, variant in variants.items():
                read = [
                    variant.totals(by_type, npv, region)
                    for region, (by_type, npv) in zip(mine, parts, strict=True)
                ]
                best = variant.least_cost(np.stack([npv for _, npv in read]))
                optimal[scenario][batch] = best
                for i, (total, _) in enumerate(read):
                    chosen = np.take_along_axis(total, best[None, None], axis=0)[0]
                    costs[scenario][i, 0, :, batch] = total[0][kept]
                    costs[scenario][i, 1, :, batch] = chosen[kept]
                if scenario not in self.physical:
                    continue
                for i, (region, (exposure, level, refa)) in enumerate(
                    zip(mine, shown, strict=True)
                ):
                    values = exposure.chosen(level, refa, best, SOLVCASES)
                    values = variant.quantities(values, region)
                    cells = None if mask is None or region in self.whole else mask[batch]
                    found[scenario][i].append(
                        {
                            name: values[name][:, kept].astype("float32")[
                                slice(None) if cells is None else cells
                            ]
                            for name in self.config.output.physical
                        }
                    )
        if whole:
            self._write_every_case(mine, pairs, every)
        if mask is not None:
            for i in (i for i, region in enumerate(mine) if region not in self.whole):
                for block in costs.values():
                    block[i][:, ~mask.T] = np.nan
        coords = {
            "year": self.years,
            "scen_mc": trajectories.names(pairs),
            **{d: self.econ[d].values for d in ("ssp", "iam")},
        }
        for scenario, store in self.physical.items():
            # a region at a time: the years a run does not keep come back as nulls here
            for i, region in enumerate(mine):
                block = {}
                for name in self.config.output.physical:
                    values = np.concatenate([part[name] for part in found[scenario][i]])
                    if mask is not None and region not in self.whole:
                        dense = np.full((*mask.shape, *shape[1:]), np.nan, "float32")
                        dense[mask] = values
                        values = dense
                    block[name] = ((self.seg_var, *coords), values.transpose(1, 0, 2, 3)[None])
                zarrio.write_region(
                    xr.Dataset(block, coords={self.seg_var: [region], **coords}), store
                )
        dims = (self.seg_var, "case", "year", "scen_mc", "ssp", "iam")
        for scenario, store in self.stores.items():
            block = xr.Dataset(
                {
                    "costs": (dims, costs[scenario]),
                    "optimal_case": (
                        (self.seg_var, "scen_mc", "ssp", "iam"),
                        np.broadcast_to(optimal[scenario], (len(mine), *shape)),
                    ),
                },
                coords={
                    self.seg_var: mine,
                    "case": [NO_ADAPTATION, "optimalfixed"],
                    "year": self.years,
                    "scen_mc": trajectories.names(pairs),
                    **{d: self.econ[d].values for d in ("ssp", "iam")},
                },
            )
            zarrio.write_region(block, store)

    def _write_every_case(self, regions, pairs, batches):
        """batches holds, for each batch of trajectories, the costs and NPV of each region."""
        from pyCIAM.constants import COSTTYPES, SOLVCASES

        costs = np.stack(
            [np.concatenate([b[i][0] for b in batches], axis=3) for i in range(len(regions))]
        )
        npv = np.stack(
            [np.concatenate([b[i][1] for b in batches], axis=1) for i in range(len(regions))]
        )
        block = xr.Dataset(
            {
                "costs": (
                    (self.seg_var, "case", "costtype", "year", "scen_mc", "ssp", "iam"),
                    costs,
                ),
                "npv": ((self.seg_var, "case", "scen_mc", "ssp", "iam"), npv),
            },
            coords={
                self.seg_var: regions,
                "case": SOLVCASES,
                "costtype": COSTTYPES,
                "year": self.model_years,
                "scen_mc": trajectories.names(pairs),
                **{d: self.econ[d].values for d in ("ssp", "iam")},
            },
        )
        zarrio.write_region(block, self.every_case)
