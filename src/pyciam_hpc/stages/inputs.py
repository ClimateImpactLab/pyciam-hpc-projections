"""Stage 2: the SLIIDERS stores pyCIAM reads, one per income, and their collapse to segments."""

import numpy as np
import xarray as xr

from pyciam_hpc import registry
from pyciam_hpc.config import ConfigError
from pyciam_hpc.stages import StoreStep, in_turn

PROJECTS = ("inequality", "regional-scc")

# The stores of inequality name the exposure cross-section, observed in 2014, after 2019.
RENAMES = {"inequality": {"K_2014": "K_2019", "pop_2014": "pop_2019"}}
# Projects whose refA values deaths with pyCIAM's own vsl, a multiple of income: their
# segment store holds none.
OWN_VSL = ("inequality",)
RHO_YEARS = slice(2000, 2014)
SEG_CHUNK = 100


def exposed(ds):
    """The population cross-section of the store, whatever year names it."""
    (name,) = [v for v in ds.data_vars if v.startswith("pop_") and "scale" not in v]
    return ds[name]


def national_population(path, countries):
    """Population by country in 2010, SSP2 of IIASA: impact regions summed by the country
    their names start with, one after another in the store's order."""
    pop = xr.open_zarr(str(path), chunks=None)["pop"]
    pop = pop.sel(ssp="SSP2", model="IIASA GDP", year=2010, drop=True).load()
    country = pop.region.astype(str).str.split("part", sep=".").isel(part=0)
    names, place = np.unique(country.values, return_inverse=True)
    people = np.zeros(len(names), dtype=pop.dtype)
    np.add.at(people, place, pop.fillna(0).values)
    by_country = xr.DataArray(people, dims="country", coords={"country": names})
    # Sint Maarten, under the code some versions of GADM give it
    by_country["country"] = by_country.country.str.replace("SMX", "SXM")
    missing = sorted(set(countries) - set(by_country.country.values))
    if missing:
        raise ConfigError(f"{path} has no population for {', '.join(missing[:5])}")
    return by_country.sel(country=countries)


def global_rho(ds, weights, population=None):
    """rho averaged over 2000-2014, then across countries with population weights."""
    rho = ds.rho.sel(year=RHO_YEARS).mean("year")
    if weights == "national_pop_ssp2_iiasa_2010":
        people = national_population(population, ds.country.values)
        # the weights of the countries that hold a rho, in the precision of the store
        total = people.where(rho.notnull(), 0).reduce(in_turn, "country")
        return (rho.fillna(0) * people).reduce(in_turn, "country") / total.where(total != 0)
    if weights != "coastal_pop_2014":
        raise ConfigError(f"weights={weights}: the stages do not support it")
    # observed population below 20 m, by country; countries without a segment get no weight
    pop = exposed(ds).sum("elev").groupby(ds.seg_country).sum().load()
    rho = rho.load()
    countries = sorted(set(rho.country.values) & set(pop.seg_country.values))
    pop = pop.sel(seg_country=countries).rename({"seg_country": "country"})
    return rho.sel(country=countries).weighted(pop).mean("country")


class IRStore(StoreStep):
    """The input store as the stages read it and, for global income, with one rho for all."""

    def dataset(self):
        income, weights = registry.income_of(self.step.key)
        source = self.step.reads["sliiders_ir"]
        ds = xr.open_zarr(str(source), chunks=None)
        names = RENAMES.get(self.config.stages, {})
        ds = ds.rename({old: new for old, new in names.items() if old in ds.data_vars})
        # without one, pyCIAM would compute a vsl of its own from ypcc
        if self.config.vsl.source == "store" and "vsl" not in ds.data_vars:
            raise ConfigError(f"vsl.source = 'store', but {source} has no vsl")
        if income == "global":
            rho = global_rho(ds, weights, self.step.reads.get("national_population"))
            ds["rho"] = rho.expand_dims(country=ds.country, year=ds.year)
        elif income != "local":
            raise ConfigError(f"income={income}: the stages do not support it")
        return ds


class SegStore(StoreStep):
    """The IR store collapsed to segments, which refA reads."""

    def dataset(self):
        from pyCIAM.utils import collapse_econ_inputs_to_seg

        seg = collapse_econ_inputs_to_seg(
            str(self.step.reads["ir"]),
            None,
            seg_var_subset=None,
            output_chunksize=SEG_CHUNK,
            seg_var=self.config.grid.seg_var,
            # pyCIAM's default, {}, is refused for local paths
            storage_options=None,
        )
        if self.config.stages in OWN_VSL and "vsl" in seg.data_vars:
            seg = seg.drop_vars("vsl")
        return seg.chunk({"seg": SEG_CHUNK})
