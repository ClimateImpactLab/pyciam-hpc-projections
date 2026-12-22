"""The SLR trajectories a GMSL bin map selects for a run."""

import numpy as np
import pandas as pd
import xarray as xr

from pyciam_hpc import zarrio
from pyciam_hpc.config import ConfigError


def of_batches(binmap, batches, path):
    """The bin map with the batches named only, in its order; all of them when none is."""
    if not batches:
        return binmap
    missing = sorted(set(batches) - set(binmap.batch.values.tolist()))
    if missing:
        raise ConfigError(f"subset.batches: {missing[:3]} are not batches of {path}")
    return binmap.sel(batch=[b for b in binmap.batch.values.tolist() if b in batches])


def batch_names(path, batches=()):
    """The name the results give each batch of a run: its position in the bin map."""
    every = xr.open_zarr(str(path), chunks=None).batch.values.tolist()
    return [f"batch{i}" for i, batch in enumerate(every) if not batches or batch in batches]


def from_binmap(path, ncc, mc_dim, years=(), batches=()):
    """(scenario, sample) of every trajectory, in the order pyCIAM gives a list of them:
    sorted, the scenario without climate change among the others.

    The bin map names a scenario and a sample for each year, bin and batch. A run takes
    each pair once, of `years` and `batches` only when given, and the scenario `ncc`,
    without climate change, with every sample of those pairs.
    """
    binmap = of_batches(xr.open_zarr(str(path), chunks=None), batches, path)
    if years:
        missing = sorted(set(years) - set(binmap.year.values.tolist()))
        if missing:
            raise ConfigError(f"subset.years: {missing[:3]} are not years of {path}")
        binmap = binmap.sel(year=list(years))
    pairs = _named(binmap, mc_dim).unique()
    if not len(pairs):
        raise ConfigError(f"{path} names no trajectory")
    without = pd.MultiIndex.from_product(
        [[ncc], pairs.get_level_values(mc_dim).unique()], names=pairs.names
    )
    return pairs.union(without)


def _named(binmap, mc_dim):
    """(scenario, sample) of each bin that names one."""
    scenario = zarrio.strings(binmap.scenario.values).ravel()
    sample = binmap[mc_dim].values.ravel()
    # a bin with too few draws for a batch leaves its cell empty
    filled = ~pd.isna(sample) & ~pd.Series(scenario).isin(["", "nan"]).values
    return pd.MultiIndex.from_arrays(
        [scenario[filled], sample[filled].astype(int)], names=["scenario", mc_dim]
    )


def read(path, index, ncc, mc_dim, years, only=(), batches=()):
    """Which years of each trajectory of `index` the bins of a map read: (year,
    trajectory), for `years`. A bin of a year reads its trajectory in that year and, with
    it, the one without climate change of the same sample. Of the years `only` and of
    `batches` when given, as from_binmap takes the map."""
    binmap = of_batches(xr.open_zarr(str(path), chunks=None), batches, path)
    out = np.zeros((len(years), len(index)), dtype=bool)
    for row, year in enumerate(np.asarray(years).tolist()):
        if year not in binmap.year.values or (only and year not in only):
            continue
        pairs = _named(binmap.sel(year=[year]), mc_dim).unique()
        without = pd.MultiIndex.from_product([[ncc], pairs.get_level_values(mc_dim)])
        position = index.get_indexer(pairs.append(without))
        if (position < 0).any():
            raise ConfigError(f"{path} reads in {year} a trajectory the run does not hold")
        out[row, position] = True
    return out


def names(index):
    """The name pyCIAM gives each trajectory: <scenario>_<sample>."""
    return [f"{scenario}_{sample}" for scenario, sample in index]
