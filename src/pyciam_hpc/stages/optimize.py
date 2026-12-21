"""Stage 5: the least-cost case of each segment, in the slot stage 4 left for it."""

from functools import cached_property

import xarray as xr

from pyciam_hpc import probe, stages, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.stages.calc import NO_ADAPTATION, segment_of
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("inequality",)


class Optimize(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["costs"]
        self.seg_var, self.mc_dim = config.grid.seg_var, config.grid.mc_dim

    @cached_property
    def costs(self):
        return xr.open_zarr(str(self.store), chunks=None)

    @cached_property
    def regions(self):
        return zarrio.strings(self.costs[self.seg_var].values)

    @cached_property
    def siblings(self):
        """{segment: positions in the store of all its seg_ir}; they share one case."""
        econ = xr.open_zarr(str(self.step.reads["ir"]), chunks=None)
        position = {region: i for i, region in enumerate(self.regions)}
        wanted = {segment_of(region) for region in position}
        out = {}
        pairs = zip(
            zarrio.strings(econ.seg.values), zarrio.strings(econ[self.seg_var].values), strict=True
        )
        for segment, region in pairs:
            if segment in wanted:
                if region not in position:
                    raise ConfigError(f"{self.store} lacks {region}; a run holds whole segments")
                out.setdefault(segment, []).append(position[region])
        return out

    def grid(self):
        chunks = self.config.chunks
        sizes = {self.seg_var: len(self.regions), self.mc_dim: self.costs.sizes[self.mc_dim]}
        return TaskGrid(
            sizes,
            {self.seg_var: chunks.seg, self.mc_dim: chunks.sample},
            {self.seg_var: chunks.seg, self.mc_dim: chunks.optimize_sample},
            column=self.seg_var,
        )

    def _cases(self):
        n = self.costs.sizes["case"]
        return {"case": slice(0, n - 1)}, {"case": slice(n - 1, n)}

    def targets(self):
        _, optimal = self._cases()
        return [
            stages.Target(self.store, "costs", optimal),
            stages.Target(self.store, "npv", optimal),
            stages.Target(self.store, "optimal_case"),
        ]

    def _check_calc(self, segments, samples):
        """Refuse a segment with a region stage 4 has not written: the sum of NPV over
        the regions skips nulls, so the gap would bend the choice for all of them."""
        solve, _ = self._cases()
        arrays = [probe.read_array(self.store, name) for name in ("costs", "npv")]
        for segment in segments:
            for i in self.siblings[segment]:
                select = {**solve, self.seg_var: slice(i, i + 1), self.mc_dim: samples}
                if any(probe.absent(array, select) for array in arrays):
                    raise stages.StepError(f"stage 4 has not written all of {segment}")

    def run(self, task):
        regions = self.regions[task.region[self.seg_var]]
        span = task.region[self.mc_dim]
        self._check_calc(sorted({segment_of(r) for r in regions}), span)
        solve, optimal = self._cases()
        stored = self.costs[["costs", "npv"]].isel({**solve, self.mc_dim: span})
        slot = self.costs.case.values[optimal["case"]]
        parts = []
        for region in regions:
            # the case with the lowest NPV over the regions of the segment, no adaptation a
            # dollar ahead
            siblings = self.siblings[segment_of(region)]
            total = stored.npv.isel({self.seg_var: siblings}).sum(self.seg_var)
            best = total.where(total.case != NO_ADAPTATION, total - 1).argmin("case")
            part = stored.sel({self.seg_var: [region]}).isel(case=best).drop_vars("case")
            part = part.expand_dims(case=slot)
            part["optimal_case"] = best.astype("uint8").expand_dims({self.seg_var: [region]})
            parts.append(part)
        zarrio.write_region(xr.concat(parts, dim=self.seg_var), self.store)
