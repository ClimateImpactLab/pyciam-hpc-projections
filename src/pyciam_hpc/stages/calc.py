"""Stage 4: the costs and NPV of every adaptation case."""

from functools import cached_property

import numpy as np
import xarray as xr

from pyciam_hpc import probe, stages, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("inequality",)


def segment_of(region):
    """The segment of a seg_ir name, as pyCIAM derives it."""
    return "_".join(str(region).split("_")[:2])


class Calc(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["costs"]
        self.seg_var, self.mc_dim = config.grid.seg_var, config.grid.mc_dim

    @cached_property
    def econ(self):
        return xr.open_zarr(str(self.step.reads["ir"]), chunks=None)

    @cached_property
    def regions(self):
        """The seg_ir of the run: the store's, or those of the subset's segments."""
        regions = zarrio.strings(self.econ[self.seg_var].values)
        subset = self.config.subset.segments
        if not subset:
            return regions
        segs = zarrio.strings(self.econ.seg.values)
        missing = sorted(set(subset) - set(segs))
        if missing:
            raise ConfigError(f"subset.segments: {', '.join(missing[:3])} not in the IR store")
        return regions[np.isin(segs, subset)]

    @cached_property
    def samples(self):
        return stages.samples(self.config, self.step.reads["slr"])

    @cached_property
    def params(self):
        return stages.params(self.config)

    def _chunks(self):
        return {self.seg_var: self.config.chunks.seg, self.mc_dim: self.config.chunks.sample}

    def templates(self):
        from pyCIAM.constants import CASES, COSTTYPES
        from pyCIAM.utils import add_attrs_to_result

        coords = {
            "case": CASES,
            "costtype": COSTTYPES,
            self.seg_var: self.regions,
            "scenario": stages.scenarios(self.config, self.step.reads["slr"]),
            self.mc_dim: self.samples,
            # pyCIAM computes every model year; only these are kept
            "year": np.asarray(self.config.output.years),
            **{d: self.econ[d].values for d in ("ssp", "iam") if d in self.econ.dims},
        }
        costs = tuple(coords)
        npv = tuple(d for d in costs if d not in ("costtype", "year"))
        ds = zarrio.template(
            coords,
            # the solve cases in one chunk and the optimal case in another, which stage 5 fills
            {"case": len(CASES) - 1, **self._chunks()},
            {
                "costs": (costs, "float32"),
                "npv": (npv, "float64"),
                "optimal_case": (tuple(d for d in npv if d != "case"), "uint8"),
            },
        )
        return {self.store: add_attrs_to_result(ds)}

    def grid(self):
        sizes = {self.seg_var: len(self.regions), self.mc_dim: len(self.samples)}
        return TaskGrid(sizes, self._chunks(), self._chunks(), column=self.seg_var)

    def targets(self):
        from pyCIAM.constants import CASES

        solve = {"case": slice(0, len(CASES) - 1)}
        return [stages.Target(self.store, "costs", solve), stages.Target(self.store, "npv", solve)]

    def _check_refa(self, regions, samples):
        """Refuse regions whose refA is not written: pyCIAM would turn it into null costs."""
        refa = probe.read_array(self.step.reads["refa"], "refA")
        stored = xr.open_zarr(str(self.step.reads["refa"]), chunks=None)
        segs, stored_samples = stored.indexes["seg"], stored.indexes[self.mc_dim]
        rows = stored_samples.get_indexer(samples)
        for seg in sorted({segment_of(r) for r in regions}):
            i = segs.get_indexer([seg])[0]
            if i < 0 or (rows < 0).any():
                raise stages.StepError(f"refA has no {seg} or not these samples")
            select = {"seg": slice(i, i + 1), self.mc_dim: slice(rows.min(), rows.max() + 1)}
            if probe.absent(refa, select):
                raise stages.StepError(f"refA is not written for {seg}")

    def run(self, task):
        from pyCIAM.constants import CASES
        from pyCIAM.run import calc_all_cases

        regions = self.regions[task.region[self.seg_var]]
        samples = self.samples[task.region[self.mc_dim]]
        self._check_refa(regions, samples)
        # without an output path pyCIAM returns every model year, and nothing but the
        # output years reaches the store
        out = calc_all_cases(
            (regions, samples),
            params=self.params,
            econ_input_path=str(self.step.reads["ir"]),
            slr_input_paths=[str(self.step.reads["slr"])],
            slr_names=[self.config.slr.name],
            output_path=None,
            refA_path=str(self.step.reads["refa"]),
            surge_input_path=str(self.step.reads["surge_lookup"]),
            seg_var=self.seg_var,
            mc_dim=self.mc_dim,
            diaz_inputs=False,
            check=False,
            # pyCIAM's default, {}, is refused for local paths
            storage_options=None,
        )
        solve = list(CASES[:-1])
        block = xr.Dataset(
            {
                "costs": out.costs.sel(year=list(self.config.output.years), case=solve),
                "npv": out.npv.sel(case=solve),
            }
        )
        zarrio.write_region(block, self.store)
