"""Stage 3 of regional-scc: one refA per segment, the adaptation height it
has before climate change. pyCIAM optimises it under the median, over the samples, of the
sea level without climate change."""

from functools import cached_property

import numpy as np
import xarray as xr

from pyciam_hpc import stages, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.stages.slr import LAND_MOTION, SEA_LEVEL
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("regional-scc",)

QUANTILE = 0.5


class MedianRefa(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["refa"]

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

    def _chunks(self):
        return {"seg": self.config.chunks.refa_seg}

    def templates(self):
        variables = {"refA": (("seg",), "f8"), "case": (("seg",), "uint8")}
        return {self.store: zarrio.template({"seg": self.segs}, self._chunks(), variables)}

    def grid(self):
        return TaskGrid({"seg": len(self.segs)}, self._chunks(), self._chunks(), column="seg")

    def targets(self):
        return [stages.Target(self.store, "refA"), stages.Target(self.store, "case")]

    @cached_property
    def sea_level(self):
        """The SLR store, once both its variables are whole."""
        stages.whole(self.step.reads["slr"], SEA_LEVEL, LAND_MOTION)
        return self.step.reads["slr"]

    def run(self, task):
        from pyCIAM.run import get_refA

        segs = self.segs[task.region["seg"]]
        refa = get_refA(
            list(segs),
            econ_input_path=str(self.step.reads["seg"]),
            slr_input_path=str(self.sea_level),
            params=stages.params(self.config),
            surge_input_path=str(self.step.reads["surge_lookup"]),
            mc_dim=self.config.grid.mc_dim,
            quantile=QUANTILE,
            eps=1,
            diaz_inputs=False,
            storage_options=None,
        )
        nulls = int(refa.refA.isnull().sum())
        if nulls:
            raise stages.StepError(f"pyCIAM gave {nulls} null refA")
        zarrio.write_region(refa[["refA", "case"]], self.store)
