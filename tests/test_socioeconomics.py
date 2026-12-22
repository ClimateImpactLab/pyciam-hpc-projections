"""The IR store rebuilt from a panel, on a small store that follows the rules."""

import json
import math
import shutil

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import write_v3

from pyciam_hpc import config as cfg
from pyciam_hpc import deflator, slurm, stages
from pyciam_hpc.stages import socioeconomics as se

COUNTRIES = ["CAN", "MEX", "USA"]
SSPS, IAMS = ["SSP2", "SSP3"], ["IIASA", "OECD"]
MODELS = ["IIASA GDP", "OECD Env-Growth"]
YEARS = np.arange(2000, 2015)
SEG_IRS = ["seg_1_IR_1", "seg_2_IR_2", "seg_2_IR_3", "seg_3_IR_4", "seg_3_IR_5"]
SEG_COUNTRY = ["USA", "MEX", "MEX", "CAN", "CAN"]
HIERIDS = {1: "USA.1", 2: "MEX.1", 3: "MEX.2", 4: "CAN.1", 5: "CAN.2"}
VSL = 170.0
BUILT = ("ypcc", "pop_scale", "ypc", "vsl", "rho", "K_scale", "interior", "wetlandservice")
SHAPE = (len(COUNTRIES), len(SSPS), len(IAMS))


def path_of(rng, shape, years, low, high):
    """A positive series by year that moves a few percent a year."""
    steps = rng.uniform(-0.03, 0.06, (*shape, years))
    return rng.uniform(low, high, (*shape, 1)) * np.exp(np.cumsum(steps, axis=-1))


def capital_by_hand(first, gdp, numbers):
    """K_scale after 2010 for one series: gdp runs from 2010 to a year past the last."""
    mpk, share, stock, out = numbers["mpk"], numbers["investment_2010"], first, []
    for t in range(1, len(gdp) - 1):
        mpk = 0.985 * mpk + 0.015 * 0.1
        steady = (gdp[t + 1] / gdp[t] - 1 + 0.04415779123600164) * 0.326 / mpk
        share = 0.98 * share + 0.02 * steady
        stock = (1 - numbers["depreciation"]) * stock + numbers["capital_per_gdp"] * share * gdp[t]
        out.append(stock)
    return out


def made_up(seed=0):
    """A store that follows the rules, and its income and population a year further."""
    rng = np.random.default_rng(seed)
    years = len(YEARS) + 1
    ypcc = path_of(rng, SHAPE, years, 5e3, 5e4)
    pop_scale = path_of(rng, SHAPE, years, 0.8, 1.2)
    ypc = path_of(rng, (len(SEG_IRS), len(SSPS), len(IAMS)), years, 5e3, 5e4)
    # nobody earns anything in IR_5, which has a vsl all the same
    ypc[4] = 0
    vsl = VSL * ypc
    vsl[4] = rng.uniform(1e6, 2e6, vsl[4].shape)
    numbers = se.countries(COUNTRIES)
    gdp = ypcc * pop_scale
    k_scale = np.repeat(path_of(rng, (len(COUNTRIES), 1, 1), years, 0.8, 1.0), 2, 1).repeat(2, 2)
    first = list(YEARS).index(2010)
    for c, s, m in np.ndindex(*SHAPE):
        mine = {name: values[c] for name, values in numbers.items()}
        mine["mpk"] = mine["mpk_per_gdp"] * gdp[c, 0, m, first]
        k_scale[c, s, m, first + 1 : -1] = capital_by_hand(
            k_scale[c, s, m, first], gdp[c, s, m, first:], mine
        )
    # land values were growing before the store's first year
    growth, level, land = rng.uniform(-0.02, 0.04, SHAPE), 0.0, np.ones(ypcc.shape)
    for t in range(1, years):
        growth = (
            -0.006
            + 0.313 * np.log(pop_scale[..., t] / pop_scale[..., t - 1])
            + 0.565 * np.log(ypcc[..., t] / ypcc[..., t - 1])
            + 0.402 * growth
        )
        level = level + growth
        land[..., t] = np.exp(level)
    interior = rng.uniform(1e4, 1e6, (len(COUNTRIES), 1, 1, 1)) * land
    trend = ("ssp", "iam", "year")

    def by(lead, values):
        return ((lead, *trend), values[..., :-1])

    ds = xr.Dataset(
        {
            "ypcc": by("country", ypcc),
            "pop_scale": by("country", pop_scale),
            "K_scale": by("country", k_scale),
            "interior": by("country", interior),
            "wetlandservice": by("country", 7 * interior),
            "ypc": by("seg_ir", ypc),
            "vsl": by("seg_ir", vsl),
            "pc": ("country", rng.uniform(1, 2, len(COUNTRIES))),
            "length": ("seg_ir", rng.uniform(1, 2, len(SEG_IRS))),
        },
        coords={
            "country": np.array(COUNTRIES, dtype=object),
            "seg_ir": np.array(SEG_IRS, dtype=object),
            "ssp": np.array(SSPS, dtype=object),
            "iam": np.array(IAMS, dtype=object),
            "year": YEARS,
            "seg_country": ("seg_ir", np.array(SEG_COUNTRY, dtype=object)),
            "impact_region": ("seg_ir", np.array([s[6:] for s in SEG_IRS], dtype=object)),
        },
    )
    ds["rho"] = ds.ypcc / (ds.ypcc + ds.ypcc.sel(country="USA", year=2000, drop=True))
    # the store's variables are by year before the country, as the builder must leave them
    ds = ds.transpose("ssp", "iam", "year", "country", "seg_ir")
    ds["K_scale"].attrs["long_name"] = "Capital scaling factor"
    return ds, ypcc, pop_scale, ypc


def values(ds, name):
    lead = "seg_ir" if "seg_ir" in ds[name].dims else "country"
    return ds[name].transpose(lead, "ssp", "iam", "year").values


@pytest.mark.parametrize("first", [2001, 2010])
def test_a_store_comes_back_from_its_own_income_and_population(first):
    old, ypcc, pop_scale, ypc = made_up()
    at = list(YEARS).index(first)
    new = se.rebuild(
        old,
        np.arange(first, 2016),
        ypcc[..., at:],
        pop_scale[..., at:],
        ypc[..., at:-1],
        se.countries(COUNTRIES),
        VSL,
    )
    for name in old.variables:
        assert new[name].dims == old[name].dims and new[name].attrs == old[name].attrs, name
        if name not in BUILT:
            assert new[name].identical(old[name]), name
    for name in ("ypcc", "pop_scale", "ypc", "rho"):
        np.testing.assert_array_equal(values(new, name), values(old, name), err_msg=name)
    for name in ("vsl", "K_scale", "interior", "wetlandservice"):
        np.testing.assert_allclose(values(new, name), values(old, name), rtol=1e-13, err_msg=name)
        # the years before the first are the store's own
        np.testing.assert_array_equal(values(new, name)[..., :at], values(old, name)[..., :at])


def test_capital_starts_from_the_marginal_product_of_one_ssp():
    old, ypcc, pop_scale, ypc = made_up()
    numbers, years = se.countries(COUNTRIES), np.arange(2001, 2016)
    base = se.rebuild(old, years, ypcc[..., 1:], pop_scale[..., 1:], ypc[..., 1:-1], numbers, VSL)
    at = list(YEARS).index(2010)
    # the GDP of 2010 enters the capital after it only as the first marginal product
    other = ypcc.copy()
    other[:, 1, :, at] *= 2
    moved = se.rebuild(old, years, other[..., 1:], pop_scale[..., 1:], ypc[..., 1:-1], numbers, VSL)
    np.testing.assert_array_equal(values(moved, "K_scale"), values(base, "K_scale"))
    other = ypcc.copy()
    other[:, 0, :, at] *= 2
    moved = se.rebuild(old, years, other[..., 1:], pop_scale[..., 1:], ypc[..., 1:-1], numbers, VSL)
    after = values(moved, "K_scale")[..., at + 1 :] / values(base, "K_scale")[..., at + 1 :]
    # under every SSP, though only one's GDP changed
    assert (after != 1).all()
    np.testing.assert_array_equal(
        values(moved, "K_scale")[..., : at + 1], values(old, "K_scale")[..., : at + 1]
    )


def test_a_fall_of_income_reaches_land_values_over_the_years_after():
    old, ypcc, pop_scale, ypc = made_up()
    numbers, years = se.countries(COUNTRIES), np.arange(2001, 2016)
    base = se.rebuild(old, years, ypcc[..., 1:], pop_scale[..., 1:], ypc[..., 1:-1], numbers, VSL)
    at = list(YEARS).index(2008)
    lower = ypcc.copy()
    lower[..., at:] *= 0.8
    fallen = se.rebuild(
        old, years, lower[..., 1:], pop_scale[..., 1:], ypc[..., 1:-1], numbers, VSL
    )
    ratio = np.log(values(fallen, "interior") / values(base, "interior"))
    step = math.log(0.8)
    np.testing.assert_allclose(ratio[..., at - 1], 0, atol=1e-12)
    np.testing.assert_allclose(ratio[..., at], 0.565 * step, rtol=1e-9)
    np.testing.assert_allclose(ratio[..., at + 1], 0.565 * 1.402 * step, rtol=1e-9)
    np.testing.assert_allclose(ratio[..., -1], 0.565 / (1 - 0.402) * step, rtol=2e-3)
    np.testing.assert_allclose(
        values(fallen, "wetlandservice") / values(fallen, "interior"), 7, rtol=1e-12
    )


def other_levels(seed=3):
    """The store's income and population from its first year, each times a number by
    country, SSP and model, so their growth is the store's."""
    old, ypcc, pop_scale, ypc = made_up()
    rng = np.random.default_rng(seed)
    richer, fuller = rng.uniform(0.5, 2, SHAPE), rng.uniform(0.5, 2, SHAPE)
    series = (ypcc * richer[..., None], pop_scale * fuller[..., None], ypc[..., :-1])
    return old, series, richer, fuller


def test_the_land_of_2000_is_the_stores_unless_another_is_asked():
    old, series, _, _ = other_levels()
    numbers, years = se.countries(COUNTRIES), np.arange(2000, 2016)
    base = se.rebuild(old, years, *series, numbers, VSL)
    # what the rule gives from the store's land of 2000, bit for bit
    grown = se.appreciation(old, series[0][..., :-1], series[1][..., :-1], 1)
    for name in ("interior", "wetlandservice"):
        kept = values(old, name)
        np.testing.assert_array_equal(values(base, name)[..., 0], kept[..., 0])
        np.testing.assert_array_equal(values(base, name)[..., 1:], (kept[..., :1] * grown)[..., 1:])
    asked = se.rebuild(old, years, *series, numbers, VSL, "store")
    for name in BUILT:
        np.testing.assert_array_equal(values(asked, name), values(base, name), err_msg=name)


def test_the_land_of_2000_follows_the_change_of_income_and_population():
    old, series, richer, fuller = other_levels()
    numbers, years = se.countries(COUNTRIES), np.arange(2000, 2016)
    base = se.rebuild(old, years, *series, numbers, VSL)
    both = se.rebuild(old, years, *series, numbers, VSL, "income-population")
    scale = richer ** (0.565 / (1 - 0.402)) * fuller ** (0.313 / (1 - 0.402))
    for name in ("interior", "wetlandservice"):
        # in 2000 and, the growth being the same, in every year after
        ratio = values(both, name) / values(base, name)
        np.testing.assert_allclose(ratio, np.broadcast_to(scale[..., None], ratio.shape), 1e-14)
    for name in set(BUILT) - {"interior", "wetlandservice"}:
        np.testing.assert_array_equal(values(both, name), values(base, name), err_msg=name)

    # MEX alone is not in the Penn World Table: its land follows its income
    numbers = {**numbers, "pwt": np.array([1, 0, 1])}
    some = se.rebuild(old, years, *series, numbers, VSL, "income-without-pwt")
    for name in ("interior", "wetlandservice"):
        ratio = values(some, name) / values(base, name)
        np.testing.assert_array_equal(values(some, name)[[0, 2]], values(base, name)[[0, 2]])
        scale = richer[1] ** (0.565 / (1 - 0.402))
        np.testing.assert_allclose(
            ratio[1], np.broadcast_to(scale[..., None], ratio[1].shape), 1e-14
        )


def test_the_land_of_2000_is_the_stores_where_the_panel_starts_later():
    old, ypcc, pop_scale, ypc = made_up()
    numbers, years = se.countries(COUNTRIES), np.arange(2005, 2016)
    series = (ypcc[..., 5:] * 2, pop_scale[..., 5:] * 2, ypc[..., 5:-1])
    base = se.rebuild(old, years, *series, numbers, VSL)
    # the rule starts from 2004, whose income and population are the store's
    both = se.rebuild(old, years, *series, numbers, VSL, "income-population")
    np.testing.assert_array_equal(values(both, "interior"), values(base, "interior"))


def panel(rng, first=2005):
    """Income and population from `first` to 2015 by region; CAN.2 has no income, MEX.2
    none of the first kind before 2012, and FRA is no country of the store."""
    regions = [*HIERIDS.values(), "CAN.3", "FRA.1"]
    shape = (3, len(regions), len(MODELS), 2016 - first)
    raw = rng.uniform(5e3, 5e4, shape).astype("float32")
    smooth = rng.uniform(5e3, 5e4, shape).astype("float32")
    raw[:, regions.index("MEX.2"), :, : 2012 - first] = np.nan
    raw[:, regions.index("CAN.2")] = np.nan
    smooth[:, regions.index("CAN.2")] = 0
    return xr.Dataset(
        {
            "raw": (("ssp", "region", "model", "year"), raw),
            "smooth": (("ssp", "region", "model", "year"), smooth),
            "pop": (("ssp", "region", "model", "year"), rng.uniform(1e3, 1e6, shape).astype("f4")),
        },
        coords={
            "ssp": ["SSP1", "SSP2", "SSP3"],
            "region": np.array(regions, dtype=object),
            "model": np.array(MODELS, dtype=object),
            "year": np.arange(first, 2016),
        },
    )


@pytest.fixture
def built(regional):
    """Run paths whose IR store comes from a panel, with what the step reads."""

    def make(fill="national", scenarios=("optimal",), **kwargs):
        (cfg.CONFIG_DIR / "subsets" / "panel.toml").write_text(
            f'[socioeconomics]\nincome = ["raw", "smooth"]\ndollar_year = 2005\n'
            f'fill = "{fill}"\nvsl_over_income = {VSL}\n\n'
            '[inputs]\npanel = "{inputs}/panel.zarr"\n'
        )
        paths = regional(scenarios, subset="panel", source="panel", **kwargs)
        if not paths.input("panel").exists():
            shutil.rmtree(paths.input("sliiders_ir"))
            write_v3(made_up()[0], paths.input("sliiders_ir"))
            panel(np.random.default_rng(1)).to_zarr(paths.input("panel"), zarr_format=2)
            names = pd.DataFrame({"hierid": HIERIDS.values()}, index=pd.Index(HIERIDS))
            paths.input("region_names").parent.mkdir(parents=True, exist_ok=True)
            names.to_parquet(paths.input("region_names"))
        return paths

    return make


def step(paths, name="socioeconomics"):
    return stages.load(paths.config, paths, paths.step(name))


def test_stage_2_reads_the_store_built_from_the_panel(built, regional):
    paths = built()
    builder = paths.step("socioeconomics")
    assert builder.stage == 2
    assert builder.reads == {
        "sliiders_ir": paths.input("sliiders_ir"),
        "panel": paths.input("panel"),
        "region_names": paths.input("region_names"),
    }
    assert builder.writes == {"sliiders_ir": paths.run / "stores/socioeconomics/sliiders-ir.zarr"}
    assert paths.step("sliiders:income-local").reads["sliiders_ir"] == paths.sliiders_ir
    assert paths.config.hash != regional().config.hash
    # with the store as the source it is the input, and no step builds it
    plain = regional()
    assert "socioeconomics" not in [s.name for s in plain.plan()]
    assert plain.step("sliiders:income-local").reads["sliiders_ir"] == plain.input("sliiders_ir")
    # a store built before stands for the step
    given = built(existing=["socioeconomics=/somewhere/sliiders-ir.zarr"])
    assert given.step("socioeconomics").existing
    assert str(given.step("sliiders:income-local").reads["sliiders_ir"]).startswith("/somewhere")


def test_a_chain_builds_the_store_before_the_steps_that_read_it(built, tmp_path):
    (tmp_path / "sea.zarr").mkdir()
    paths = built(existing=[f"slr={tmp_path / 'sea.zarr'}"])
    ready, waiting = slurm.survey(paths.config, paths)
    assert [work.step.name for work in ready] == ["socioeconomics"]
    assert waiting[0] == "sliiders:income-local"
    step(paths).run()
    ready, waiting = slurm.survey(paths.config, paths)
    assert [work.step.name for work in ready] == ["sliiders:income-local"]
    assert "socioeconomics" not in waiting


def test_the_panel_gives_income_population_and_what_follows(built):
    paths = built()
    runner = step(paths)
    runner.run()
    new = xr.open_zarr(runner.store, chunks=None)
    old = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    source = xr.open_zarr(paths.input("panel"), chunks=None)
    factor = deflator.factor(2005, 2019)
    numbers = se.countries(COUNTRIES)
    at = list(YEARS).index(2005)

    def of(name, region, year=2008, ssp="SSP3", model=MODELS[1]):
        cell = source[name].sel(region=region, year=year, ssp=ssp, model=model)
        return float(cell.astype("float64"))

    def cell(name, year=2008, **where):
        return float(new[name].sel(year=year, ssp="SSP3", iam="OECD", **where))

    # national income: the regions with income, by their population; before 2012 MEX.2
    # has it of the second kind
    people = {r: of("pop", r) for r in ("MEX.1", "MEX.2", "CAN.1", "CAN.2", "CAN.3")}
    mexico = of("raw", "MEX.1") * people["MEX.1"] + of("smooth", "MEX.2") * people["MEX.2"]
    mexico = mexico / (people["MEX.1"] + people["MEX.2"]) * factor
    assert cell("ypcc", country="MEX") == pytest.approx(mexico, rel=1e-14)
    canada = of("raw", "CAN.1") * people["CAN.1"] + of("raw", "CAN.3") * people["CAN.3"]
    canada = canada / (people["CAN.1"] + people["CAN.3"]) * factor
    assert cell("ypcc", country="CAN") == pytest.approx(canada, rel=1e-14)
    # population counts every region
    everyone = people["CAN.1"] + people["CAN.2"] + people["CAN.3"]
    assert cell("pop_scale", country="CAN") == pytest.approx(
        everyone / numbers["population_2014"][0], rel=1e-14
    )
    # a region's income is its own, or its country's where it has none
    assert cell("ypc", seg_ir="seg_2_IR_3") == pytest.approx(of("smooth", "MEX.2") * factor)
    assert cell("ypc", seg_ir="seg_2_IR_3", year=2013) == pytest.approx(
        of("raw", "MEX.2", 2013) * factor
    )
    assert cell("ypc", seg_ir="seg_3_IR_5") == cell("ypcc", country="CAN")
    np.testing.assert_allclose(values(new, "vsl")[..., at:], VSL * values(new, "ypc")[..., at:])
    usa = new.ypcc.sel(country="USA", year=2000, drop=True)
    np.testing.assert_array_equal(new.rho.values, (new.ypcc / (new.ypcc + usa)).values)
    # the years before the panel's, and capital through 2010, are the input store's
    for name in BUILT:
        last = list(YEARS).index(2010) + 1 if name == "K_scale" else at
        np.testing.assert_array_equal(values(new, name)[..., :last], values(old, name)[..., :last])
        assert not np.array_equal(values(new, name)[..., last:], values(old, name)[..., last:])
        assert new[name].dims == old[name].dims
    np.testing.assert_array_equal(new.pc.values, old.pc.values)
    assert json.loads(new.attrs["socioeconomics"]) == {
        "income": ["raw", "smooth"],
        "dollar_year": 2005,
        "years": [2005, 2014],
        "filled": {"smooth": {"MEX.2": "2005-2011"}, "national": {"CAN.2": "2005-2014"}},
    }
    # stage 2 reads it
    assert step(paths, "sliiders:income-local").dataset().ypcc.identical(new.ypcc)


def test_a_region_without_income_may_keep_none(built):
    paths = built(fill="none")
    new = step(paths).dataset()
    old = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    assert (new.ypc.sel(seg_ir="seg_3_IR_5") == 0).all()
    assert new.vsl.sel(seg_ir="seg_3_IR_5").identical(old.vsl.sel(seg_ir="seg_3_IR_5"))
    assert json.loads(new.attrs["socioeconomics"])["filled"]["none"] == {"CAN.2": "2005-2014"}


def test_a_panel_that_cannot_give_the_store_is_refused(built):
    paths = built()
    source = xr.open_zarr(paths.input("panel"), chunks=None).load()

    def again(ds):
        shutil.rmtree(paths.input("panel"))
        ds.to_zarr(paths.input("panel"), zarr_format=2)

    again(source.sel(year=slice(2005, 2014)))
    with pytest.raises(stages.StepError, match="are not every year from one of the store's to"):
        step(paths).dataset()
    again(source.drop_vars("smooth"))
    with pytest.raises(cfg.ConfigError, match="has no smooth"):
        step(paths).dataset()
    again(source.sel(ssp=["SSP1", "SSP2"]))
    with pytest.raises(cfg.ConfigError, match="has no ssp SSP3"):
        step(paths).dataset()
    again(source.where(~source.region.astype(str).str.startswith("USA")))
    with pytest.raises(stages.StepError, match="has no income for USA in 2005"):
        step(paths).dataset()
    again(source.sel(region=[r for r in source.region.values if not r.startswith("MEX")]))
    with pytest.raises(stages.StepError, match="has no region of MEX"):
        step(paths).dataset()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('fill = "national"', None),
        ('fill = "zero"', "socioeconomics.fill = 'zero' is not one of national, none"),
        ('fill = "none"\nincome = []', "socioeconomics.income names no variable"),
        ('fill = "none"\nvsl_over_income = 0', "vsl_over_income must be positive"),
        ('fill = "none"\ndollar_year = 1900', "socioeconomics.dollar_year: gdpdef.csv has no 1900"),
        ('land_2000 = "fund"', "land_2000 = 'fund' is not one of store, income-population"),
    ],
)
def test_the_panel_settings_are_checked(regional, text, message):
    table = {"income": '["raw"]', "dollar_year": "2005", "vsl_over_income": "170.0"}
    for line in text.splitlines():
        key, _, value = line.partition(" = ")
        table[key] = value
    lines = "\n".join(f"{key} = {value}" for key, value in table.items())
    (cfg.CONFIG_DIR / "subsets" / "panel.toml").write_text(f"[socioeconomics]\n{lines}\n")
    if message is None:
        assert regional(subset="panel").config.socioeconomics.fill == "national"
    else:
        with pytest.raises(cfg.ConfigError, match=message):
            regional(subset="panel")


def test_the_source_is_the_store_or_the_panel(regional):
    assert regional(source="panel").config.from_panel and not regional().config.from_panel
    with pytest.raises(cfg.ConfigError, match="source = 'both' is not one of store, panel"):
        regional(source="both")


def test_the_land_of_2000_is_a_setting_of_the_panel(built, regional):
    scaled = ['socioeconomics.land_2000="income-population"']
    with pytest.raises(cfg.ConfigError, match="scales land values by a panel's income"):
        regional(overrides=scaled)
    paths, other = built(), built(overrides=scaled)
    assert paths.config.socioeconomics.land_2000 == "store"
    assert other.config.hash != paths.config.hash
    # a panel that starts with the store, in 2000
    shutil.rmtree(paths.input("panel"))
    panel(np.random.default_rng(1), 2000).to_zarr(paths.input("panel"), zarr_format=2)
    base, new = step(paths).dataset(), step(other).dataset()
    assert "land_2000" not in json.loads(base.attrs["socioeconomics"])
    assert json.loads(new.attrs["socioeconomics"])["land_2000"] == "income-population"
    old = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    ratio = values(new, "interior") / values(base, "interior")
    income = values(new, "ypcc")[..., 0] / values(old, "ypcc")[..., 0]
    people = values(new, "pop_scale")[..., 0] / values(old, "pop_scale")[..., 0]
    scale = income ** (0.565 / (1 - 0.402)) * people ** (0.313 / (1 - 0.402))
    np.testing.assert_allclose(ratio, np.broadcast_to(scale[..., None], ratio.shape), 1e-13)
    assert not np.allclose(scale, 1)
    np.testing.assert_array_equal(values(new, "K_scale"), values(base, "K_scale"))


def test_the_default_land_of_2000_leaves_the_hash_alone():
    base = cfg.resolve("rcc", "regional-scc")
    assert base.socioeconomics.land_2000 == "store" and base.hash[:12] == "aeaa49506598"
    other = cfg.resolve(
        "rcc", "regional-scc", overrides=['socioeconomics.land_2000="income-without-pwt"']
    )
    assert other.hash != base.hash


def test_years_read_as_spans():
    assert se.spans([2004, 2000, 2001, 2002, 2010]) == "2000-2002, 2004, 2010"


def test_every_country_of_the_table_has_its_numbers():
    table = se.countries(["USA", "CHN"])
    assert set(table) == {
        "population_2014",
        "depreciation",
        "investment_2010",
        "mpk_per_gdp",
        "capital_per_gdp",
        "pwt",
    }
    assert table["population_2014"].tolist() == [318673411.0, 1399453965.0]
    assert se.countries(["USA", "CUB", "PRK"])["pwt"].tolist() == [1, 0, 0]
    names = xr.DataArray(pd.read_csv(se.COUNTRIES, comment="#").country)
    assert int((se.countries(names.values.tolist())["pwt"] == 0).sum()) == 49
    with pytest.raises(cfg.ConfigError, match="sliiders-countries has no XXX"):
        se.countries(["USA", "XXX"])
