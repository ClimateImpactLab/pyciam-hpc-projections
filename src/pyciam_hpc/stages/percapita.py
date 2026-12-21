"""Stage 7: per-capita damages by GMSL bin, for the trajectories of a bin map.

For each impact region, year, bin and batch, the bin map names a trajectory. `histclim` is
the cost of the least-cost case in that year under the same sample without climate change,
and `delta` the cost under the trajectory less that one, both divided by the region's
population.

The physical quantities a run stores go by bin the same way, each as `<name>_histclim` and
`<name>_delta`, undivided; the storm deaths also for each 100,000 people of the region.
"""

from functools import cached_property

import dask
import numpy as np
import pandas as pd
import xarray as xr

from pyciam_hpc import config as cfg
from pyciam_hpc import registry, stages, trajectories, zarrio
from pyciam_hpc.stages import physical
from pyciam_hpc.tasks import TaskGrid

PROJECTS = ("regional-scc",)

CASE = "optimalfixed"
GMSL = "gsl_msl05"
REGION_CHUNK = 100
YEAR_CHUNK = 10
ORDER = ("region", "year", "batch", "slr", "model", "ssp")
PARTS = ("histclim", "delta")
RATE = "storm_deaths_per_100k"


class PerCapita(stages.TaskStep):
    def __init__(self, config, paths, step):
        super().__init__(config, paths, step)
        self.store = step.writes["percapita"]
        self.mc_dim = config.grid.mc_dim
        # the quantities by region and where they go by bin, when a run stores them
        self.physical, self.by_bin = step.reads.get("physical"), step.writes.get("physical")

    @cached_property
    def quantities(self):
        """{name by region: unit}, with the deaths for each 100,000 people last."""
        names = {
            name: unit
            for quantity in self.config.output.physical
            for name, unit in physical.BY_REGION[quantity].items()
        }
        if "storm_deaths" in names:
            names[RATE] = "people per 100,000 per year"
        return names

    @cached_property
    def final(self):
        return xr.open_zarr(str(self.step.reads["final"]), chunks=None)

    @cached_property
    def binmap(self):
        """The bin map, of the subset's batches."""
        path = self.step.reads["binmap"]
        binmap = xr.open_zarr(str(path), chunks=None).load()
        return trajectories.of_batches(binmap, self.config.subset.batches, path)

    @cached_property
    def batches(self):
        return trajectories.batch_names(self.step.reads["binmap"], self.config.subset.batches)

    @cached_property
    def population(self):
        return xr.open_zarr(str(self.step.reads["population"]), chunks=None)["pop"]

    @cached_property
    def years(self):
        """The years both the bin map and the finals have: of a subset, its own."""
        common = set(self.binmap.year.values.tolist()) & set(self.final.year.values.tolist())
        if self.config.subset.years:
            common &= set(self.config.subset.years)
        if not common:
            raise stages.StepError("the bin map and the finals share no year")
        return np.array(sorted(common))

    @cached_property
    def regions(self):
        """(impact region, its name in the population store) for the regions of the finals
        that have a population there."""
        table = pd.read_parquet(self.step.reads["region_names"], columns=["hierid"]).hierid
        known = set(zarrio.strings(self.population.region.values))
        out = []
        for region in zarrio.strings(self.final[self.config.grid.agg_var].values):
            number = int(region.split("_")[1])
            if number not in table.index:
                raise stages.StepError(f"{self.step.reads['region_names']} has no region {number}")
            if table.loc[number] in known:
                out.append((region, table.loc[number]))
        if not out:
            raise stages.StepError("no region of the finals has a population")
        return out

    @cached_property
    def models(self):
        """The population's name for each IAM of the finals."""
        names = self.config.output.iam_names
        return [names.get(iam, iam) for iam in zarrio.strings(self.final.iam.values)]

    @cached_property
    def positions(self):
        """Where in the finals the trajectory of each year, batch and bin is, with and
        without climate change; -1 for an empty bin or a trajectory the run left out."""
        binmap = self.binmap.sel(year=self.years).transpose("year", "batch", "slr")
        position = {name: i for i, name in enumerate(zarrio.strings(self.final.scen_mc.values))}
        scenario = zarrio.strings(binmap.scenario.values)
        sample = binmap[self.mc_dim].values
        ncc = f"ncc_{self.config.slr.name}"
        with_, without = (np.full(scenario.shape, -1) for _ in range(2))
        for index in np.ndindex(scenario.shape):
            if scenario[index] in ("", "nan") or pd.isna(sample[index]):
                continue
            with_[index] = position.get(f"{scenario[index]}_{int(sample[index])}", -1)
            without[index] = position.get(f"{ncc}_{int(sample[index])}", -1)
        return with_, without

    def templates(self):
        coords = {
            "region": [name for _, name in self.regions],
            "year": self.years,
            "batch": self.batches,
            "slr": self.binmap.slr.values,
            "model": self.models,
            "ssp": self.final.ssp.values,
        }
        ds = zarrio.template(
            coords,
            {"region": REGION_CHUNK, "year": YEAR_CHUNK},
            {"histclim": (ORDER, "float32"), "delta": (ORDER, "float32")},
        )
        ds.attrs = {"units": "USD per capita", **self.final.attrs}
        if not self.by_bin:
            return {self.store: ds}
        found = zarrio.template(
            coords,
            {"region": REGION_CHUNK, "year": YEAR_CHUNK},
            {f"{n}_{part}": (ORDER, "float32") for n in self.quantities for part in PARTS},
        )
        for name, unit in self.quantities.items():
            for part in PARTS:
                found[f"{name}_{part}"].attrs["units"] = unit
        found.attrs = self.final.attrs
        return {self.store: ds, self.by_bin: found}

    def grid(self):
        chunk = {"region": REGION_CHUNK}
        return TaskGrid({"region": len(self.regions)}, chunk, chunk, column="region")

    def targets(self):
        targets = [stages.Target(self.store, name) for name in PARTS]
        if self.by_bin:
            names = [f"{n}_{part}" for n in self.quantities for part in PARTS]
            targets += [stages.Target(self.by_bin, name) for name in names]
        return targets

    def run(self, task):
        regions = self.regions[task.region["region"]]
        with_, without = self.positions
        years = np.arange(len(self.years))[:, None, None]
        chosen = (with_ >= 0) & (without >= 0)
        costs = self.final.costs.sel(case=CASE, year=self.years)
        costs = costs.transpose(self.config.grid.agg_var, "year", "scen_mc", "ssp", "iam")
        people = self.population.sel(
            year=self.years, ssp=self.final.ssp.values, model=self.models
        ).transpose("region", "year", "ssp", "model")
        histclim, delta = [], []
        for region, name in regions:
            mine = costs.sel({self.config.grid.agg_var: region}).values
            # by year, batch and bin, then SSP and IAM
            changed, same = mine[years, with_], mine[years, without]
            # a run may keep of a trajectory only the years the bins read
            every = self.config.trajectories.keep == "all"
            if np.isnan(mine if every else np.stack([changed, same])[:, chosen]).any():
                raise stages.StepError(f"null costs in the final of {region}")
            pop = people.sel(region=name).values[:, None, None]
            valid = chosen[..., None, None] & (pop > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                histclim.append(np.where(valid, same / pop, np.nan))
                delta.append(np.where(valid, (changed - same) / pop, np.nan))
        inner = ("region", "year", "batch", "slr", "ssp", "model")
        block = xr.Dataset(
            {"histclim": (inner, np.stack(histclim)), "delta": (inner, np.stack(delta))},
            coords={
                "region": [name for _, name in regions],
                "year": self.years,
                "batch": self.batches,
                "slr": self.binmap.slr.values,
                "ssp": self.final.ssp.values,
                "model": self.models,
            },
        )
        zarrio.write_region(block, self.store)
        if self.by_bin:
            found = self._by_bin(regions, people, years, with_, without, chosen)
            block = xr.Dataset({k: (inner, v) for k, v in found.items()}, coords=block.coords)
            zarrio.write_region(block, self.by_bin)

    def _by_bin(self, regions, people, years, with_, without, chosen):
        """Each quantity of some regions under the sample without climate change and its
        change under the trajectory: {name: (region, year, batch, slr, ssp, model)}."""
        store = xr.open_zarr(str(self.physical), chunks=None).sel(year=self.years)
        valid = chosen[..., None, None]
        out = {f"{n}_{part}": [] for n in self.quantities for part in PARTS}
        for region, name in regions:
            pop = people.sel(region=name).values[:, None, None]
            for quantity in self.quantities:
                source = "storm_deaths" if quantity == RATE else quantity
                mine = store[source].sel({self.config.grid.agg_var: region})
                mine = mine.transpose("year", "scen_mc", "ssp", "iam").values
                changed, same = mine[years, with_], mine[years, without]
                # a region with no coast behind a dike has no dike height
                if source != "dike_height" and np.isnan(np.stack([changed, same])[:, chosen]).any():
                    raise stages.StepError(f"null {source} of {region} in a year the bins read")
                scale, known = 1, valid
                if quantity == RATE:
                    with np.errstate(divide="ignore"):
                        scale, known = 1e5 / pop, valid & (pop > 0)
                with np.errstate(invalid="ignore"):
                    out[f"{quantity}_histclim"].append(np.where(known, same * scale, np.nan))
                    out[f"{quantity}_delta"].append(
                        np.where(known, (changed - same) * scale, np.nan)
                    )
        return {name: np.stack(values).astype("float32") for name, values in out.items()}


class Combined(stages.StoreStep):
    """The per-capita results of a run's scenarios in one store, along `adapt_type`, under
    the names the project gives them."""

    def labels(self):
        names = registry.load_names(cfg.CONFIG_DIR / "scenarios.toml").get(self.config.project, {})
        by_id = {}
        for name, scenario in names.items():
            by_id.setdefault(scenario.id, name)
        return {key: by_id.get(key, key) for key in self.step.reads}

    def dataset(self):
        labels = self.labels()
        parts = [
            xr.open_zarr(str(self.step.reads[key]), chunks={}).expand_dims(adapt_type=[label])
            for key, label in sorted(labels.items(), key=lambda item: item[1])
        ]
        ds = xr.concat(parts, dim="adapt_type", join="exact", combine_attrs="drop_conflicts")
        ds = ds.transpose("adapt_type", *ORDER)
        return ds.chunk({"adapt_type": 1, "region": REGION_CHUNK, "year": YEAR_CHUNK})

    def run(self, overwrite=False):
        # in this thread, as the rest of the process
        with dask.config.set(scheduler="synchronous"):
            super().run(overwrite)


class BinLevels(stages.StoreStep):
    """The global mean sea level of each bin: the bin map's, for the years and under the
    batch names of the per-capita results, which a reader sets beside it."""

    def dataset(self):
        binmap = xr.open_zarr(str(self.step.reads["binmap"]), chunks=None)
        results = xr.open_zarr(str(self.step.reads["percapita"]), chunks=None)
        if GMSL not in binmap:
            raise stages.StepError(f"{self.step.reads['binmap']} has no {GMSL}")
        binmap = trajectories.of_batches(
            binmap, self.config.subset.batches, self.step.reads["binmap"]
        )
        level = binmap[GMSL].sel(year=results.year.values).load().rename("gmsl")
        return level.assign_coords(batch=results.batch.values).to_dataset()
