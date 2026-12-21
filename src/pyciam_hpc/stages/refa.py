"""Stage 3: refA, the adaptation height each segment has before climate change."""

import tempfile
from functools import cached_property
from pathlib import Path

import numpy as np
import xarray as xr

from pyciam_hpc import stages, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("inequality",)


class Refa(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["refa"]
        self.mc_dim = config.grid.mc_dim

    @cached_property
    def store_segs(self):
        return zarrio.strings(xr.open_zarr(str(self.step.reads["seg"]), chunks=None).seg.values)

    @cached_property
    def segs(self):
        """The segments of the run: the seg store's, or the subset's."""
        segs = self.store_segs
        subset = self.config.subset.segments
        if not subset:
            return segs
        missing = sorted(set(subset) - set(segs))
        if missing:
            raise ConfigError(f"subset.segments: {', '.join(missing[:3])} not in the seg store")
        return segs[np.isin(segs, subset)]

    @cached_property
    def store_samples(self):
        slr = xr.open_zarr(str(self.step.reads["slr"]), chunks=None)
        return slr[self.mc_dim].values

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
        # pyCIAM's calc_all_cases drops a case coordinate from refA, so the store has one
        ones = np.ones((len(samples), len(segs)), "int8")
        return ds.assign_coords(case=(dims, ones))

    def templates(self):
        return {self.store: self._template(self.samples, self.segs, self._chunks())}

    def grid(self):
        sizes = {"seg": len(self.segs), self.mc_dim: len(self.samples)}
        return TaskGrid(sizes, self._chunks(), self._chunks(), column="seg")

    def targets(self):
        return [stages.Target(self.store, "refA")]

    def _get_refa(self, segs, samples, store):
        from pyCIAM.run import get_refA

        get_refA(
            (segs, samples),
            output_path=str(store),
            econ_input_path=str(self.step.reads["seg"]),
            slr_input_path=str(self.step.reads["slr"]),
            params=self.params,
            surge_input_path=str(self.step.reads["surge_lookup"]),
            mc_dim=self.mc_dim,
            diaz_inputs=False,
            eps=1,
            # pyCIAM's default, {}, is refused for local paths
            storage_options=None,
        )

    def run(self, task):
        segs = self.segs[task.region["seg"]]
        samples = self.samples[task.region[self.mc_dim]]
        # pyCIAM's get_refA squeezes away every dimension of one element, and fails on
        # one segment or one sample: either runs with another one, which is not kept
        wide = stages.with_another(segs, self.store_segs, "segment")
        many = stages.with_another(samples, self.store_samples, "sample")
        if len(wide) == len(segs) and len(many) == len(samples):
            self._get_refa(segs, samples, self.store)
            return
        with tempfile.TemporaryDirectory() as folder:
            store = Path(folder) / "refa.zarr"
            zarrio.write_template(self._template(many, wide, {}), store)
            self._get_refa(wide, many, store)
            refa = xr.open_zarr(store, chunks=None).refA.load()
        kept = refa.sel({"seg": list(segs), self.mc_dim: list(samples)}).drop_vars("case")
        zarrio.write_region(kept.to_dataset(name="refA"), self.store)
