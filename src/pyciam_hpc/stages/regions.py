"""Stage 6 of regional-scc: the costs summed to impact regions, in the output
year's dollars, and with them the physical quantities a run stores.

The last digits of a float32 sum depend on the order of its terms. pyCIAM's own runs added
the seg_ir of a region one after another, in the order of the IR store, and so does this.
"""

from functools import cached_property

import numpy as np
import xarray as xr

from pyciam_hpc import deflator, probe, stages, zarrio
from pyciam_hpc.stages import physical
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("regional-scc",)

# as pyCIAM's runs chunked their finals: about 100 MB with every year and trajectory
REGION_CHUNK = 2
TASK_REGIONS = 8


class Regions(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.seg_var, self.agg_var = config.grid.seg_var, config.grid.agg_var
        self.store = step.writes["final"]
        dollars = config.dollars
        # US GDP implicit price deflator (BEA, FRED GDPDEF): store year to output year dollars
        self.factor = deflator.factor(dollars.store_year, dollars.output_year)
        self.bins = config.trajectories.keep == "bins"
        # the quantities by seg_ir and where they go by region, when a run stores them
        self.physical, self.found = step.reads.get("physical"), step.writes.get("physical")

    @cached_property
    def costs(self):
        return xr.open_zarr(str(self.step.reads["costs"]), chunks=None).costs

    @cached_property
    def members(self):
        """{impact region: positions in the costs store of its seg_ir, in the IR store's
        order}, for the regions the run covers in full, in the order the IR store first
        names them. A region with a seg_ir outside the run would be a part of its sum."""
        econ = xr.open_zarr(str(self.step.reads["ir"]), chunks=None)
        position = {r: i for i, r in enumerate(zarrio.strings(self.costs[self.seg_var].values))}
        members, partial = {}, set()
        pairs = zip(
            zarrio.strings(econ[self.agg_var].values),
            zarrio.strings(econ[self.seg_var].values),
            strict=True,
        )
        for region, seg_ir in pairs:
            if seg_ir in position:
                members.setdefault(region, []).append(position[seg_ir])
            else:
                partial.add(region)
        whole = {region: found for region, found in members.items() if region not in partial}
        if not whole:
            raise stages.StepError("the run covers no impact region in full")
        return whole

    def templates(self):
        costs = self.costs
        coords = {
            self.agg_var: list(self.members),
            **{d: costs[d].values for d in costs.dims if d != self.seg_var},
        }
        ds = zarrio.template(
            coords,
            {self.agg_var: REGION_CHUNK},
            {"costs": (tuple(coords), "float32")},
            zarrio.SPARSE if self.bins else None,
        )
        extra = [c for c in costs.coords if c not in costs.dims and costs[c].dims == ("scen_mc",)]
        ds = ds.assign_coords({c: ("scen_mc", zarrio.strings(costs[c].values)) for c in extra})
        ds.attrs = {"dollar_year": self.config.dollars.output_year}
        if self.factor != 1:
            ds.attrs["deflator"] = "US GDP implicit price deflator (BEA, FRED GDPDEF)"
            ds.attrs["deflator_factor"] = self.factor
        if not self.found:
            return {self.store: ds}
        units = {
            name: unit
            for quantity in self.config.output.physical
            for name, unit in physical.BY_REGION[quantity].items()
        }
        variables = {name: (tuple(d for d in coords if d != "case"), "float32") for name in units}
        variables["coast_length"] = ((self.agg_var,), "float64")
        variables["capital_exposed"] = ((self.agg_var, "year", "ssp", "iam"), "float64")
        found = zarrio.template(
            coords, {self.agg_var: REGION_CHUNK}, variables, zarrio.SPARSE if self.bins else None
        )
        found = found.drop_vars("case").assign_coords(
            {c: ("scen_mc", zarrio.strings(costs[c].values)) for c in extra}
        )
        for name, unit in (units | physical.OF_REGION).items():
            found[name].attrs["units"] = unit
        found.attrs = ds.attrs
        return {self.store: ds, self.found: found}

    def grid(self):
        sizes = {self.agg_var: len(self.members)}
        return TaskGrid(
            sizes, {self.agg_var: REGION_CHUNK}, {self.agg_var: TASK_REGIONS}, self.agg_var
        )

    def targets(self):
        targets = [stages.Target(self.store, "costs")]
        if self.found:
            names = [n for q in self.config.output.physical for n in physical.BY_REGION[q]]
            targets += [stages.Target(self.found, n) for n in (*names, *physical.OF_REGION)]
        return targets

    def run(self, task):
        regions = list(self.members)[task.region[self.agg_var]]
        array = probe.read_array(self.step.reads["costs"], "costs")
        totals = []
        for region in regions:
            total = None
            for i in self.members[region]:
                # a chunk never written would read as nulls, or as zero costs
                if probe.absent(array, {self.seg_var: slice(i, i + 1)}):
                    name = self.costs[self.seg_var].values[i]
                    raise stages.StepError(f"stages 4 and 5 have not written {name}")
                part = self.costs.isel({self.seg_var: i}).values
                nulls = np.isnan(part)
                if nulls.any() and not self.bins:
                    raise stages.StepError(f"null costs in {self.costs[self.seg_var].values[i]}")
                # the years a run does not keep are null in every seg_ir of a region
                if total is not None and not np.array_equal(nulls, np.isnan(total)):
                    name = self.costs[self.seg_var].values[i]
                    raise stages.StepError(f"{name} keeps other years than the seg_ir before it")
                # float32, one seg_ir after another
                total = part if total is None else total + part
            totals.append(total)
        total = np.stack(totals)
        if self.factor != 1:
            total = (total.astype("float64") * self.factor).astype("float32")
        dims = (self.agg_var, *(d for d in self.costs.dims if d != self.seg_var))
        coords = {self.agg_var: regions, **{d: self.costs[d].values for d in dims[1:]}}
        zarrio.write_region(xr.Dataset({"costs": (dims, total)}, coords=coords), self.store)
        if self.found:
            del coords["case"]
            zarrio.write_region(xr.Dataset(self._found(regions), coords=coords), self.found)

    def _found(self, regions):
        """The quantities of some regions: their seg_ir one after another in float32, as
        the costs. Dollars in those of the output year."""
        from pyCIAM.constants import SOLVCASES

        store = xr.open_zarr(str(self.physical), chunks=None)
        chosen = xr.open_zarr(str(self.step.reads["costs"]), chunks=None).optimal_case
        econ = xr.open_zarr(str(self.step.reads["ir"]), chunks=None)
        econ = econ.sel({self.seg_var: zarrio.strings(self.costs[self.seg_var].values)})
        length = econ.length.values
        capital = econ.K_2014.sum("elev") * econ.K_scale.sel(
            country=econ.seg_country, year=self.costs.year.values
        )
        capital = capital.transpose(self.seg_var, "year", "ssp", "iam").values
        how = np.array([physical.kind(case)[0] for case in SOLVCASES])
        inner = tuple(d for d in self.costs.dims if d not in (self.seg_var, "case"))
        arrays = {q: probe.read_array(self.physical, q) for q in self.config.output.physical}
        out = {}

        def add(name, region, part):
            # the years a run does not keep stay null: they are in every seg_ir of a region
            sums = out.setdefault(name, {})
            if region in sums and not np.array_equal(np.isnan(part), np.isnan(sums[region])):
                raise stages.StepError(f"{name}: the seg_ir of {region} keep different years")
            sums[region] = sums[region] + part if region in sums else part

        for region in regions:
            for i in self.members[region]:
                case = how[chosen.isel({self.seg_var: i}).transpose(*inner[1:]).values]
                behind, away = (case == k for k in (physical.PROTECT, physical.RETREAT))
                for quantity in self.config.output.physical:
                    if probe.absent(arrays[quantity], {self.seg_var: slice(i, i + 1)}):
                        name = self.costs[self.seg_var].values[i]
                        raise stages.StepError(
                            f"stages 4 and 5 have not written {quantity} of {name}"
                        )
                    part = store[quantity].isel({self.seg_var: i}).transpose(*inner).values
                    if np.isnan(part).any() and not self.bins:
                        name = self.costs[self.seg_var].values[i]
                        raise stages.StepError(f"null {quantity} in {name}")
                    if quantity == "people_displaced":
                        add("people_displaced_planned", region, part * away)
                        add(
                            "people_displaced_reactive",
                            region,
                            part * (case == physical.NO_ADAPTATION),
                        )
                    elif quantity == "height":
                        kept = np.where(np.isnan(part), np.float32(np.nan), np.float32(1))
                        add("protected_coast", region, kept * np.float32(length[i]) * behind)
                        add("retreated_coast", region, kept * np.float32(length[i]) * away)
                        add("dike_height", region, part * np.float32(length[i]) * behind)
                    else:
                        add(quantity, region, part)
        if "dike_height" in out:
            # the mean over the coast behind a dike, null where there is none
            for region, total in out["dike_height"].items():
                coast = out["protected_coast"][region]
                with np.errstate(divide="ignore", invalid="ignore"):
                    out["dike_height"][region] = np.where(coast > 0, total / coast, np.nan)
        dollars = [
            n for q, names in physical.BY_REGION.items() for n, u in names.items() if "USD" in u
        ]
        data = {}
        for name, sums in out.items():
            values = np.stack([sums[region] for region in regions]).astype("float32")
            if name in dollars and self.factor != 1:
                values = (values.astype("float64") * self.factor).astype("float32")
            data[name] = ((self.agg_var, *inner), values)
        members = [self.members[region] for region in regions]
        data["coast_length"] = ((self.agg_var,), [length[m].sum() for m in members])
        data["capital_exposed"] = (
            (self.agg_var, "year", "ssp", "iam"),
            np.stack([capital[m].sum(axis=0) for m in members]) * self.factor,
        )
        return data
