"""Stage 3: refA, the adaptation height each segment has before climate change, under
each sample of the sea level without it."""

from functools import cached_property

import numpy as np
import xarray as xr

from pyciam_hpc import stages, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.stages.calc import NO_ADAPTATION
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("inequality",)

# pyCIAM's name for the sea level without climate change of an SLR store without a name
NO_CHANGE = "ncc"


class Refa(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["refa"]
        self.mc_dim = config.grid.mc_dim

    @cached_property
    def segs(self):
        """The segments of the run: the seg store's, or the subset's."""
        segs = zarrio.strings(xr.open_zarr(str(self.step.reads["seg"]), chunks=None).seg.values)
        subset = self.config.subset.segments
        if not subset:
            return segs
        missing = sorted(set(subset) - set(segs))
        if missing:
            raise ConfigError(f"subset.segments: {', '.join(missing[:3])} not in the seg store")
        return segs[np.isin(segs, subset)]

    @cached_property
    def samples(self):
        return stages.samples(self.config, self.step.reads["slr"])

    @cached_property
    def params(self):
        return stages.params(self.config)

    def _chunks(self):
        return {"seg": self.config.chunks.refa_seg, self.mc_dim: self.config.chunks.sample}

    def _template(self, samples, segs, chunks):
        dims = (self.mc_dim, "seg")
        ds = zarrio.template({self.mc_dim: samples, "seg": segs}, chunks, {"refA": (dims, "f8")})
        # the refA stores of the references hold a case coordinate, which nothing reads
        ones = np.ones((len(samples), len(segs)), "int8")
        return ds.assign_coords(case=(dims, ones))

    def templates(self):
        return {self.store: self._template(self.samples, self.segs, self._chunks())}

    def grid(self):
        sizes = {"seg": len(self.segs), self.mc_dim: len(self.samples)}
        return TaskGrid(sizes, self._chunks(), self._chunks(), column="seg")

    def targets(self):
        return [stages.Target(self.store, "refA")]

    def run(self, task):
        from pyCIAM.constants import SOLVCASES
        from pyCIAM.io import load_ciam_inputs
        from pyCIAM.run import calc_costs

        segs = self.segs[task.region["seg"]]
        samples = self.samples[task.region[self.mc_dim]]
        inputs, sea, surge = load_ciam_inputs(
            str(self.step.reads["seg"]),
            str(self.step.reads["slr"]),
            self.params,
            selectors={"seg": list(segs)},
            surge_lookup_store=str(self.step.reads["surge_lookup"]),
            mc_dim=self.mc_dim,
            scen_mc_filter=stages.pairs([NO_CHANGE], samples, self.mc_dim),
            include_cc=False,
            include_ncc=True,
            quantiles=None,
            # pyCIAM's default, {}, is refused for local paths
            storage_options=None,
            **self.params["refA_scenario_selectors"],
        )
        sea = stages.by_sample(sea, self.mc_dim).squeeze("scenario", drop=True)
        costs, heights = calc_costs(inputs, sea, surge_lookup=surge, return_year0_hts=True)
        costs, heights = costs.sel(case=SOLVCASES), heights.sel(case=SOLVCASES)
        npv = (costs.sum("costtype") * inputs.dfact).sel(year=slice(inputs.npv_start, None))
        npv = npv.sum("year")
        # the first height of the case with the lowest NPV, no adaptation a dollar ahead
        npv = npv.where(npv.case != NO_ADAPTATION, npv - 1)
        refa = heights.isel(case=npv.argmin("case")).drop_vars("case")
        zarrio.write_region(refa.to_dataset(name="refA"), self.store)
