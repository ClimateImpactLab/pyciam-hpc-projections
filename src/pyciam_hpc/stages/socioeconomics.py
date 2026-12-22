"""Stage 2: the IR store with its income, population, capital and land values rebuilt
from a panel of income and population by impact region.

The panel gives national income and population, each region's income, and what follows
from them by the rules the input store follows. The years before the panel's first are
the input store's; so is everything else in it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from pyciam_hpc import deflator, zarrio
from pyciam_hpc.config import ConfigError
from pyciam_hpc.stages import StepError, StoreStep

PROJECTS = ("inequality", "regional-scc")

# By country: the population pop_scale is over, the numbers of the capital projection,
# and whether the Penn World Table has it.
COUNTRIES = Path(__file__).resolve().parents[3] / "data" / "sliiders-countries.csv"

# rho is income over income plus that of this country in this year
RHO_REFERENCE = ("USA", 2000)

# The capital projection of SLIIDERS (Dellink et al. 2017). Capital is the input store's
# through CAPITAL_START. After it, each year keeps MPK_KEPT of the distance of the marginal
# product of capital to MPK_LONG_RUN and INVESTMENT_KEPT of that of investment over GDP to
# the share that holds capital over GDP steady.
CAPITAL_START = 2010
CAPITAL_SSP = "SSP2"
MPK_KEPT, MPK_LONG_RUN = 0.985, 0.1
INVESTMENT_KEPT = 0.98
CAPITAL_SHARE = 0.326
DEPRECIATION = 0.04415779123600164

# The log growth of land and wetland values in a year: a constant, the log growth of
# population and of income per capita times these, and this share of last year's growth.
LAND_CONSTANT, LAND_POPULATION, LAND_INCOME, LAND_KEPT = -0.006, 0.313, 0.565, 0.402
# What a lasting change of income or population does to them in the end: each log point
# of it, its coefficient over what is not kept of a year's growth (0.945 and 0.523).
LAND_INCOME_LASTING = LAND_INCOME / (1 - LAND_KEPT)
LAND_POPULATION_LASTING = LAND_POPULATION / (1 - LAND_KEPT)

ORDER = ("ssp", "iam", "year")


def countries(names, path=COUNTRIES):
    """The file's numbers, {column: values}, for these countries in their order."""
    table = pd.read_csv(path, comment="#", index_col="country", float_precision="round_trip")
    missing = [name for name in names if name not in table.index]
    if missing:
        raise ConfigError(f"{Path(path).stem} has no {', '.join(missing[:5])}")
    return {column: table[column].reindex(names).to_numpy() for column in table.columns}


def country_of(regions):
    """The country each region's name starts with."""
    names = np.array([str(region).split(".")[0] for region in regions])
    # Sint Maarten, under the code some versions of GADM give it
    names[names == "SMX"] = "SXM"
    return names


def read_panel(path, income, ssps, models, first, last):
    """The panel's years from first to last, by (region, ssp, model, year) in float64:
    income, the first of the `income` variables with a positive value; population; and
    which variable the income is, by its position, -1 where none has a value."""
    panel = xr.open_zarr(str(path), chunks=None)
    for name in (*income, "pop"):
        if name not in panel.data_vars:
            raise ConfigError(f"{path} has no {name}")
    for dim, wanted in (("ssp", ssps), ("model", models)):
        missing = sorted(set(wanted) - set(zarrio.strings(panel[dim].values).tolist()))
        if missing:
            raise ConfigError(f"{path} has no {dim} {', '.join(missing)}")
    years = panel.year.values
    years = years[(years >= first) & (years <= last)]
    part = panel.sel(ssp=list(ssps), model=list(models), year=years)
    dims = ("region", "ssp", "model", "year")
    pop = part["pop"].transpose(*dims).values.astype("float64")
    value = np.full(pop.shape, np.nan)
    source = np.full(pop.shape, -1, dtype="int8")
    for position, name in enumerate(income):
        x = part[name].transpose(*dims).values
        take = (source < 0) & np.isfinite(x) & (x > 0)
        value[take], source[take] = x[take], position
    return zarrio.strings(panel.region.values), years, value, pop, source


def by_country(values, place, n):
    """Values by region added to n countries, one region after another in their order."""
    out = np.zeros((n, *values.shape[1:]))
    np.add.at(out, place, values)
    return out


def rho(income, names, years):
    country, year = RHO_REFERENCE
    reference = income[names.index(country), :, :, list(years).index(year)]
    return income / (income + reference[:, :, None])


def appreciation(old, income, people, start):
    """What multiplies a land value of the year before `start`, by year from `start` on.
    The growth of that year before is what the input store's own series give for it."""

    def growth(logs, i):
        return logs[..., i] - logs[..., i - 1]

    def rate(population, per_capita, i, last):
        return (
            LAND_CONSTANT
            + LAND_POPULATION * growth(population, i)
            + LAND_INCOME * growth(per_capita, i)
            + LAND_KEPT * last
        )

    kept = [np.log(_values(old, name, "country")) for name in ("pop_scale", "ypcc", "interior")]
    # the rule, solved for the growth of the year before
    last = (growth(kept[2], start) - rate(kept[0], kept[1], start, 0)) / LAND_KEPT
    population, per_capita = np.log(people), np.log(income)
    level, out = 0.0, np.ones(income.shape)
    for i in range(start, income.shape[-1]):
        last = rate(population, per_capita, i, last)
        level = level + last
        out[..., i] = np.exp(level)
    return out


def land_scale(old, income, people, numbers, at, land):
    """What multiplies the land values of the year at index `at`, from which the rule
    grows them, by (country, ssp, iam); None where they stay the input store's. It is the
    income of that year over the store's, to the power of a lasting change, and with
    "income-population" the same for population. "income-without-pwt" scales only the
    countries the Penn World Table lacks."""
    if land == "store":
        return None

    def over(new, name):
        return new[..., at] / _values(old, name, "country")[..., at]

    scale = over(income, "ypcc") ** LAND_INCOME_LASTING
    if land == "income-population":
        return scale * over(people, "pop_scale") ** LAND_POPULATION_LASTING
    return np.where(numbers["pwt"][:, None, None] == 0, scale, 1.0)


def capital(kept, gdp, gdp_after, numbers, ssps, years):
    """K_scale: the input store's through CAPITAL_START, then the projection on this GDP.
    gdp_after is the GDP of the year after the last."""

    def by(name):
        return numbers[name][:, None, None]

    first = list(years).index(CAPITAL_START)
    after = np.concatenate([gdp[..., 1:], gdp_after[..., None]], axis=-1)
    # the marginal product of the first year, from the GDP of one SSP for each model
    ssp = list(ssps).index(CAPITAL_SSP)
    mpk = by("mpk_per_gdp") * gdp[:, ssp : ssp + 1, :, first]
    investment = by("investment_2010")
    out = kept.copy()
    stock = kept[..., first]
    for i in range(first + 1, len(years)):
        mpk = MPK_KEPT * mpk + (1 - MPK_KEPT) * MPK_LONG_RUN
        steady = (after[..., i] / gdp[..., i] - 1 + DEPRECIATION) * CAPITAL_SHARE / mpk
        investment = INVESTMENT_KEPT * investment + (1 - INVESTMENT_KEPT) * steady
        stock = (1 - by("depreciation")) * stock + by("capital_per_gdp") * investment * gdp[..., i]
        out[..., i] = stock
    return out


def _values(old, name, lead):
    return old[name].transpose(lead, *ORDER).values


def rebuild(old, years, ypcc, pop_scale, ypc, numbers, vsl_over_income, land="store"):
    """The store `old` with its income, population, capital and land values from these
    series. years are theirs: they end a year after the store's last, for the growth of
    its last year. ypcc and pop_scale are by (country, ssp, iam, year) over them, ypc by
    (seg_ir, ssp, iam, year) over those of the store, 0 where a region has no income.
    land is socioeconomics.land_2000."""
    store_years = old.year.values
    start, n = int(np.searchsorted(store_years, years[0])), len(store_years)
    if list(years) != list(range(int(store_years[start]), int(store_years[-1]) + 2)):
        raise StepError(
            f"the panel's years, {years[0]} to {years[-1]}, are not every year from one of "
            f"the store's to {int(store_years[-1]) + 1}"
        )
    names = zarrio.strings(old.country.values).tolist()

    def spliced(name, new, lead):
        return np.concatenate([_values(old, name, lead)[..., :start], new[..., : n - start]], -1)

    income = spliced("ypcc", ypcc, "country")
    people = spliced("pop_scale", pop_scale, "country")
    regional = spliced("ypc", ypc, "seg_ir")
    # a region without income keeps the vsl it had
    kept = _values(old, "vsl", "seg_ir")
    vsl = np.where(regional > 0, vsl_over_income * regional, kept)
    vsl[..., :start] = kept[..., :start]
    out = {
        "ypcc": (income, "country"),
        "pop_scale": (people, "country"),
        "ypc": (regional, "seg_ir"),
        "vsl": (vsl, "seg_ir"),
        "rho": (rho(income, names, store_years), "country"),
        "K_scale": (
            capital(
                _values(old, "K_scale", "country"),
                income * people,
                ypcc[..., -1] * pop_scale[..., -1],
                numbers,
                zarrio.strings(old.ssp.values),
                store_years,
            ),
            "country",
        ),
    }
    # land values grow from the last year whose income and population are the store's
    first = max(start, 1)
    grown = appreciation(old, income, people, first)
    scale = land_scale(old, income, people, numbers, first - 1, land)
    for name in ("interior", "wetlandservice"):
        kept = _values(old, name, "country")
        values = kept[..., first - 1 : first] * grown
        values[..., :first] = kept[..., :first]
        if scale is not None:
            values[..., first - 1 :] *= scale[..., None]
        out[name] = (values, "country")
    new = old.copy()
    for name, (values, lead) in out.items():
        place = [(lead, *ORDER).index(dim) for dim in old[name].dims]
        new[name] = old[name].copy(data=values.transpose(place))
    return new


def spans(years):
    """Years as text: 2000-2004, 2010."""
    runs = []
    for year in sorted(int(y) for y in years):
        if runs and year == runs[-1][1] + 1:
            runs[-1][1] = year
        else:
            runs.append([year, year])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


class PanelStore(StoreStep):
    """The input store with the socioeconomic variables of a panel."""

    def dataset(self):
        settings = self.config.socioeconomics
        old = xr.open_zarr(str(self.step.reads["sliiders_ir"]), chunks=None)
        numbers = countries(zarrio.strings(old.country.values).tolist())
        years, ypcc, pop_scale, ypc, filled = self.series(old, numbers)
        new = rebuild(
            old, years, ypcc, pop_scale, ypc, numbers, settings.vsl_over_income, settings.land_2000
        )
        described = {
            "income": list(settings.income),
            "dollar_year": settings.dollar_year,
            "years": [int(years[0]), int(years[-2])],
            "filled": filled,
        }
        if settings.land_2000 != "store":
            described["land_2000"] = settings.land_2000
        new.attrs["socioeconomics"] = json.dumps(described)
        return new

    def series(self, old, numbers):
        """From the panel, in the store's dollars: its years, which run a year past the
        store's; ypcc and pop_scale by (country, ssp, iam, year); ypc by (seg_ir, ssp,
        iam, year) without the last year; and the regions whose income was filled."""
        settings, path = self.config.socioeconomics, self.step.reads["panel"]
        names = zarrio.strings(old.country.values).tolist()
        iams = zarrio.strings(old.iam.values).tolist()
        labels = self.config.output.iam_names
        unnamed = [iam for iam in iams if iam not in labels]
        if unnamed:
            raise ConfigError(f"output.iam_names has no {', '.join(unnamed)}")
        regions, years, income, pop, source = read_panel(
            path,
            settings.income,
            zarrio.strings(old.ssp.values).tolist(),
            [labels[iam] for iam in iams],
            int(old.year[0]),
            int(old.year[-1]) + 1,
        )
        place = pd.Index(names).get_indexer(country_of(regions))
        inside, found = place >= 0, source >= 0
        absent = sorted(set(names) - set(np.array(names)[place[inside]]))
        if absent:
            raise StepError(f"{path} has no region of {', '.join(absent[:5])}")

        def national(values):
            return by_country(values[inside], place[inside], len(names))

        # national income: the mean over the regions with income, by their population
        earners = national(np.where(found, pop, 0.0))
        if (earners == 0).any():
            country, _, _, year = (int(i[0]) for i in np.nonzero(earners == 0))
            raise StepError(f"{path} has no income for {names[country]} in {years[year]}")
        factor = deflator.factor(settings.dollar_year, self.config.dollars.store_year)
        ypcc = national(np.where(found, income * pop, 0.0)) / earners * factor
        pop_scale = national(np.nan_to_num(pop)) / numbers["population_2014"][:, None, None, None]

        rows = self._rows(old, regions)
        ypc, found = income[rows][..., :-1] * factor, found[rows][..., :-1]
        if settings.fill == "national":
            own = pd.Index(names).get_indexer(zarrio.strings(old.seg_country.values))
            ypc = np.where(found, ypc, ypcc[own][..., :-1])
        else:
            ypc = np.where(found, ypc, 0.0)
        filled = self._filled(source[rows][..., :-1], regions[rows], years[:-1])
        return years, ypcc, pop_scale, ypc, filled

    def _rows(self, old, regions):
        """The panel's row of each seg_ir's impact region."""
        table = pd.read_parquet(self.step.reads["region_names"], columns=["hierid"]).hierid
        numbers = [int(r.split("_")[1]) for r in zarrio.strings(old.impact_region.values)]
        rows = pd.Index(regions).get_indexer(table.reindex(numbers))
        if (rows < 0).any():
            number = numbers[int(np.argmax(rows < 0))]
            raise StepError(f"{self.step.reads['panel']} has no region for impact region {number}")
        return rows

    def _filled(self, source, regions, years):
        """{rule: {region: years}} for the income that is not the first variable's."""
        settings = self.config.socioeconomics
        rules = {position: name for position, name in enumerate(settings.income) if position}
        rules[-1] = settings.fill
        out = {}
        for position, rule in rules.items():
            hit = (source == position).any(axis=(1, 2))
            for row in np.nonzero(hit.any(axis=1))[0]:
                out.setdefault(rule, {})[str(regions[row])] = spans(years[hit[row]])
        return out
