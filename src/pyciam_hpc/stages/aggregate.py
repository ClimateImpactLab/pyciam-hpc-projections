"""Stage 6: the output cases summed to impact regions, in the output year's dollars."""

from functools import cached_property

import dask
import flox  # noqa: F401  without it xarray adds the groups in another order
import numpy as np
import xarray as xr

from pyciam_hpc import deflator, stages, zarrio
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("inequality",)

REGION_CHUNK = 2


def by_group(block, groups, chunk):
    """block summed over the values of each group along the groups' dimension.

    The last digits of a float32 sum depend on the order of its terms. The order here is the
    one xarray gives a Dask array of the whole dimension in chunks of `chunk`: the terms of a
    chunk first, then the chunks four at a time. The reference finals were added this way. A
    block with part of the dimension gives its groups the sums the whole one would.
    """
    (dim,) = groups.dims
    whole = block.reindex({dim: groups[dim].values}, fill_value=0, copy=False)
    chunked = whole.chunk({d: chunk if d == dim else -1 for d in whole.dims})
    present = np.unique(groups.sel({dim: block[dim].values}).values)
    total = chunked.groupby(groups).sum().sel({groups.name: present})
    # in this thread, as the rest of the process
    with dask.config.set(scheduler="synchronous", split_every=4):
        return total.compute()


class Aggregate(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.seg_var, self.agg_var = config.grid.seg_var, config.grid.agg_var
        self.mc_dim = config.grid.mc_dim
        dollars = config.dollars
        # US GDP implicit price deflator (BEA, FRED GDPDEF): store year to output year dollars
        self.factor = deflator.factor(dollars.store_year, dollars.output_year)

    @cached_property
    def costs(self):
        return xr.open_zarr(str(self.step.reads["costs"]), chunks=None).costs

    @cached_property
    def regions(self):
        """The impact region of every seg_ir of the IR store, in its order."""
        econ = xr.open_zarr(str(self.step.reads["ir"]), chunks=None)
        seg_irs = zarrio.strings(econ[self.seg_var].values)
        values = zarrio.strings(econ[self.agg_var].values)
        return xr.DataArray(
            values, dims=self.seg_var, coords={self.seg_var: seg_irs}, name=self.agg_var
        )

    @cached_property
    def region_of(self):
        """The impact region of each seg_ir of the costs store."""
        return self.regions.sel({self.seg_var: zarrio.strings(self.costs[self.seg_var].values)})

    @cached_property
    def gadmids(self):
        return np.array([int(r.split("_")[1]) for r in np.unique(self.region_of.values)])

    @cached_property
    def coastal(self):
        """Which gadmids the coastal view keeps: those of the reference output."""
        reference = xr.open_zarr(str(self.step.reads["coastal_gadmids"]), chunks=None)
        return np.isin(self.gadmids, reference.gadmid.values.astype(int))

    def _views(self):
        """{view: (store, region dimension, its values)}."""
        writes = self.step.writes
        regions = np.unique(self.region_of.values)
        return {
            "final": (writes["final"], self.agg_var, regions),
            "gadmid": (writes["gadmid"], "gadmid", self.gadmids),
            "gadmid_coastal": (writes["gadmid_coastal"], "gadmid", self.gadmids[self.coastal]),
        }

    def _iams(self):
        names = self.config.output.iam_names
        return [names.get(i, i) for i in zarrio.strings(self.costs.iam.values)]

    def templates(self):
        out = self.config.output
        templates = {}
        for store, dim, values in self._views().values():
            coords = {
                "case": list(out.cases),
                "costtype": self.costs.costtype.values,
                dim: values,
                "scenario": self.costs.scenario.values,
                self.mc_dim: self.costs[self.mc_dim].values,
                "year": np.asarray(out.years),
                "ssp": list(out.ssps),
                "iam": self._iams(),
            }
            ds = zarrio.template(
                coords,
                {dim: REGION_CHUNK, self.mc_dim: self.config.chunks.sample},
                {"costs": (tuple(coords), "float32")},
            )
            ds.attrs = {"dollar_year": self.config.dollars.output_year}
            if self.factor != 1:
                ds.attrs["deflator"] = "US GDP implicit price deflator (BEA, FRED GDPDEF)"
                ds.attrs["deflator_factor"] = self.factor
            templates[store] = ds
        return templates

    def grid(self):
        chunk = {self.mc_dim: self.config.chunks.sample}
        sizes = {self.mc_dim: self.costs.sizes[self.mc_dim]}
        return TaskGrid(sizes, chunk, chunk, column=self.mc_dim)

    def targets(self):
        return [stages.Target(store, "costs") for store, _, _ in self._views().values()]

    def run(self, task):
        out = self.config.output
        parts = []
        for case in out.cases:
            block = (
                self.costs.sel(case=[case], ssp=list(out.ssps), year=list(out.years))
                .isel({self.mc_dim: task.region[self.mc_dim]})
                .load()
            )
            # the sum skips nulls, which would pass for zero costs
            nulls = int(block.isnull().sum())
            if nulls:
                raise stages.StepError(f"{nulls} null costs for {case}; stages 4 and 5 first")
            parts.append(by_group(block, self.regions, self.config.chunks.seg))
        total = xr.concat(parts, dim="case").assign_coords(iam=self._iams())
        if self.factor != 1:
            total = (total.astype("float64") * self.factor).astype("float32")
        by_gadmid = total.rename({self.agg_var: "gadmid"}).assign_coords(gadmid=self.gadmids)
        views = self._views()
        zarrio.write_region(total.to_dataset(name="costs"), views["final"][0])
        zarrio.write_region(by_gadmid.to_dataset(name="costs"), views["gadmid"][0])
        zarrio.write_region(
            by_gadmid.isel(gadmid=self.coastal).to_dataset(name="costs"),
            views["gadmid_coastal"][0],
        )
