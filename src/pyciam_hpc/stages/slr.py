"""Stage 1: local sea level at the site nearest to each segment, from the store of SSP
samples, and the sea level without climate change.

That store holds every sample of each workflow and scenario on a grid of sites, in chunks
of many sites. pyCIAM reads one site per segment, so the step keeps those sites, and of the
pairs of workflow and scenario the ones that are not interpolated from another scenario.

Without climate change the sea moves with the land alone. A second step takes it as one
scenario less the same scenario computed without land motion, sample by sample.
"""

from functools import cached_property
from itertools import product

import numpy as np
import xarray as xr

from pyciam_hpc import probe, stages, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("regional-scc",)

RAW = "sea_level_change"
# the variable pyCIAM reads, in the raw store's units
SEA_LEVEL = "lsl_msl05"
# what pyCIAM reads for the scenario without climate change
LAND_MOTION = "lsl_ncc_msl05"
NO_VLM = "sea_level_change"
DTYPE = np.dtype("int16")
# A read of one site decompresses a chunk, and a store of single sites would be thousands
# of files. A task spans several chunks, so its sites come from few chunks of the raw store.
SITE_CHUNK = 16
TASK_SITES = 64
# one scenario where SEA_LEVEL has them all: a task's sites in one chunk
LAND_MOTION_CHUNK = 64


class SiteSeaLevel(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["slr"]

    @cached_property
    def raw(self):
        return xr.open_zarr(str(self.step.reads["samples"]), chunks=None)

    @cached_property
    def positions(self):
        """Where the sites of the run are in the raw store, in its order: the site
        nearest to each segment of the IR store, or of the subset's segments."""
        from pyCIAM.io import get_nearest_slrs

        econ = xr.open_zarr(str(self.step.reads["sliiders_ir"]), chunks=None)
        where = econ[["seg_lon", "seg_lat"]].to_dataframe()
        subset = self.config.subset.segments
        if subset:
            segs = zarrio.strings(econ.seg.values)
            missing = sorted(set(subset) - set(segs))
            if missing:
                raise ConfigError(f"subset.segments: {', '.join(missing[:3])} not in the IR store")
            where = where[np.isin(segs, subset)]
        # as pyCIAM matches them when it reads the store this step writes
        nearest = get_nearest_slrs(self.raw.rename(location="site_id"), where)
        return np.unique(self.raw.indexes["location"].get_indexer(nearest.values))

    @cached_property
    def pairs(self):
        """(workflow, scenario) positions of the pairs that are their own source, with
        the names the store gives them."""
        source = self.raw.correlation_source.transpose("workflow", "scenario").values
        workflows, scenarios = self.raw.workflow.values, self.raw.scenario.values
        kept = [
            (w, s)
            for w in range(len(workflows))
            for s in range(len(scenarios))
            if source[w, s] == scenarios[s]
        ]
        if not kept:
            raise stages.StepError("the sample store has no scenario that is its own source")
        names = [f"{scenarios[s]}_{workflows[w]}" for w, s in kept]
        return np.array(kept).T, names

    def templates(self):
        raw, where = self.raw, {"location": self.positions}
        coords = {
            "site_id": raw.location.values[self.positions],
            "sample": raw["sample"].values,
            "year": raw.year.values,
            "scenario": self.pairs[1],
        }
        ds = zarrio.template(coords, {"site_id": SITE_CHUNK}, {SEA_LEVEL: (tuple(coords), DTYPE)})
        # pyCIAM finds the nearest site from these, and converts from the units it is told
        ds = ds.assign_coords({c: ("site_id", raw[c].isel(where).values) for c in ("lon", "lat")})
        ds[SEA_LEVEL].attrs["units"] = raw[RAW].attrs["units"]
        return {self.store: ds}

    def grid(self):
        sizes = {"site_id": len(self.positions)}
        return TaskGrid(sizes, {"site_id": SITE_CHUNK}, {"site_id": TASK_SITES}, column="site_id")

    def targets(self):
        return [stages.Target(self.store, SEA_LEVEL)]

    @cached_property
    def layout(self):
        """The raw array's chunks, and how many sites one holds."""
        array = probe.read_array(self.step.reads["samples"], RAW)
        return array, array.chunks[array.dims.index("location")]

    def chunk_files(self, task):
        """The chunk files of the raw store that hold the sites of a task."""
        array, along = self.layout
        files = []
        for block in np.unique(self.positions[task.region["site_id"]] // along):
            first = int(block) * along
            select = {"location": slice(first, first + 1)}
            files += [array.file(index) for index in product(*array.ranges(select))]
        return files

    def run(self, task):
        positions = self.positions[task.region["site_id"]]
        # a chunk file that is absent would read as nulls of a store that has none there
        absent = [f for f in self.chunk_files(task) if not f.is_file()]
        if absent:
            raise stages.StepError(
                f"the sample store lacks {len(absent)} chunk files of these sites, "
                f"the first {absent[0]}"
            )
        (workflows, scenarios), names = self.pairs
        raw = self.raw[RAW].transpose("location", "sample", "year", "scenario", "workflow")
        along = self.layout[1]
        limits = np.iinfo(DTYPE)
        out = np.empty((len(positions), raw.sizes["sample"], raw.sizes["year"], len(names)), DTYPE)
        # one chunk of sites at a time: all its workflows and scenarios come with it
        for block in np.unique(positions // along):
            here = positions // along == block
            values = raw.isel(location=positions[here]).values[..., scenarios, workflows]
            if np.isnan(values).any():
                raise stages.StepError(f"nulls in the sample store at sites {positions[here]}")
            if values.min() < limits.min or values.max() > limits.max:
                raise stages.StepError(f"sea level at sites {positions[here]} is beyond {DTYPE}")
            # towards zero, as the store pyCIAM read was cast
            out[here] = values.astype(DTYPE)
        dims = ("site_id", "sample", "year", "scenario")
        block = xr.Dataset(
            {SEA_LEVEL: (dims, out)},
            coords={
                "site_id": self.raw.location.values[positions],
                "sample": self.raw["sample"].values,
                "year": self.raw.year.values,
                "scenario": names,
            },
        )
        zarrio.write_region(block, self.store)


class NoClimateChange(stages.TaskStep):
    """The sea level without climate change of the sites of the SLR store, added to it."""

    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["slr"]

    @cached_property
    def sites(self):
        return xr.open_zarr(str(self.store), chunks=None)[["lon", "lat"]].load()

    @cached_property
    def no_vlm(self):
        """Sea level without land motion by (lon, lat, sample, year), under the names of
        the SLR store."""
        ds = xr.open_zarr(str(self.step.reads["no_vlm"]), chunks=None)
        ds = ds.rename(
            {old: new for old, new in (("samples", "sample"), ("years", "year")) if old in ds.dims}
        )
        array = ds[NO_VLM]
        if not {"lon", "lat", "sample", "year"} <= set(array.dims):
            raise stages.StepError(f"{self.step.reads['no_vlm']}: {NO_VLM} is by {array.dims}")
        return array

    def _chunks(self):
        return {"site_id": LAND_MOTION_CHUNK}

    def _template(self):
        store = xr.open_zarr(str(self.store), chunks=None)
        coords = {d: store[d].values for d in ("site_id", "sample", "year")}
        ds = zarrio.template(coords, self._chunks(), {LAND_MOTION: (tuple(coords), DTYPE)})
        ds[LAND_MOTION].attrs["units"] = store[SEA_LEVEL].attrs["units"]
        return ds

    def prepare(self, overwrite=False):
        """Add the variable to the store, which the first step of the stage wrote."""
        if overwrite or not (self.store / LAND_MOTION).exists():
            ds = self._template().drop_vars(["site_id", "sample", "year"])
            ds.to_zarr(self.store, mode="a", zarr_format=zarrio.ZARR_FORMAT, compute=False)

    def templates(self):
        # the store is another step's; cli asks which stores are missing before a shard runs
        return {} if (self.store / LAND_MOTION).exists() else {self.store / LAND_MOTION: None}

    def grid(self):
        sizes = {"site_id": self.sites.sizes["site_id"]}
        return TaskGrid(sizes, self._chunks(), self._chunks(), column="site_id")

    def targets(self):
        return [stages.Target(self.store, LAND_MOTION)]

    def run(self, task):
        name = self.config.slr.no_vlm_scenario
        store = xr.open_zarr(str(self.store), chunks=None)
        if name not in store.scenario.values:
            raise ConfigError(f"slr.no_vlm_scenario = {name!r} is not a scenario of {self.store}")
        span = task.region["site_id"]
        if probe.absent(probe.read_array(self.store, SEA_LEVEL), {"site_id": span}):
            raise stages.StepError("the sea level of these sites is not written yet")
        total = store[SEA_LEVEL].isel(site_id=span).sel(scenario=name).load()
        no_vlm = self.no_vlm
        lons, lats = (no_vlm[d].values.astype(int) for d in ("lon", "lat"))
        sites = self.sites.isel(site_id=span)
        out = np.empty(total.transpose("site_id", "sample", "year").shape, DTYPE)
        for i, (lon, lat) in enumerate(zip(sites.lon.values, sites.lat.values, strict=True)):
            where = {"lon": np.flatnonzero(lons == lon), "lat": np.flatnonzero(lats == lat)}
            if any(len(found) != 1 for found in where.values()):
                raise stages.StepError(f"the store without land motion has no site {lon}, {lat}")
            still = no_vlm.isel({d: int(found[0]) for d, found in where.items()})
            still = still.sel(sample=total["sample"].values, year=total.year.values)
            values = still.transpose("sample", "year").values
            if np.isnan(values).any():
                raise stages.StepError(f"nulls without land motion at {lon}, {lat}")
            # each cast to whole millimetres first, as the store pyCIAM read was built
            out[i] = total.isel(site_id=i).transpose("sample", "year").values - values.astype(DTYPE)
        block = xr.Dataset(
            {LAND_MOTION: (("site_id", "sample", "year"), out)},
            coords={
                "site_id": total.site_id.values,
                "sample": total["sample"].values,
                "year": total.year.values,
            },
        )
        zarrio.write_region(block, self.store)
