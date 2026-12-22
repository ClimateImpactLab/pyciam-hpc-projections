"""The physical quantities against the costs of pyCIAM 1.5.0: each quantity times its unit
value is pyCIAM's cost of that type, in every case."""

import numpy as np
import pytest
import xarray as xr
from conftest import installed_pyciam, needs_project

from pyciam_hpc.stages import StepError, physical

YEARS = np.arange(2005, 2031)
ELEV = np.arange(0.25, 4, 0.5)
SSPS, IAMS = ["SSP2", "SSP3"], ["IIASA", "OECD"]
REGION = "seg_00001_IR_1"
REFA = 0.4
SOCIO = ("year", "ssp", "iam")


@pytest.fixture
def region():
    """pyCIAM's inputs of one region, its sea level for seven trajectories and its surge
    lookup, in the shapes load_ciam_inputs gives. Land rent is the same at every
    elevation, so that land lost has one unit value."""
    rng = np.random.default_rng(11)
    shape = (len(YEARS), len(SSPS), len(IAMS))
    growth = 1.01 ** (YEARS - 2005)[:, None, None] * rng.uniform(0.9, 1.1, shape)

    def by_year(low, high):
        return (("seg", *SOCIO), rng.uniform(low, high, (1, *shape)))

    def by_bin(low, high):
        cross = rng.uniform(low, high, (1, len(ELEV)))
        return (("seg", "elev", *SOCIO), cross[..., None, None, None] * growth)

    bounds = np.stack([ELEV - 0.25, ELEV + 0.25], axis=1)
    inputs = xr.Dataset(
        {
            "elev_bounds": (("elev", "bound"), bounds),
            "landarea": (("seg", "elev"), rng.uniform(1, 5, (1, len(ELEV)))),
            # more wetland than land in the second bin
            "wetland": (("seg", "elev"), [[0.5, 6.0, 0.0, 1.0, 0.2, 0.0, 0.3, 0.1]]),
            "pop": by_bin(100, 5000),
            "K": by_bin(1e6, 5e7),
            "landrent": by_year(1e4, 2e5),
            "ypc": by_year(5e3, 5e4),
            "vsl": by_year(1e6, 9e6),
            "rho": by_year(0.1, 0.6),
            "wetlandservice": by_year(1e4, 5e5),
            "surge_height": (("seg", "return_period"), [[0.9, 1.3, 1.7, 2.2]]),
            "length": ("seg", [12.5]),
            "mobcapfrac": ("seg", [0.25]),
            "pc": ("seg", [2.8e6]),
            "at_start": ("at_start", [2005, 2010, 2020]),
            "movefactor": 7.6,
            "reactive_retreat_factor": 1.5,
            "capmovefactor": 0.1,
            "democost": 0.05,
            "depr": 0.2,
            "pcfixedfrac": 0.3,
            "wall_maintcost": 0.02,
            "wall_width2height": 1.7,
            "wmaxrate": 0.01,
        },
        coords={
            "seg": [REGION],
            "elev": ELEV,
            "bound": ["lower", "upper"],
            "year": YEARS,
            "ssp": SSPS,
            "iam": IAMS,
            "return_period": [10, 100, 1000, 10000],
        },
    )
    t = (YEARS - 2005) / 25
    paths = [
        0 * t,
        1.2 * t,
        -0.5 * t,
        0.8 * np.sin(6 * t),
        2.0 * t**2,
        0.003 * (YEARS - 2005),
        1.5 * t - 0.6 * np.sin(9 * t),
    ]
    sea = xr.DataArray(
        np.array(paths)[:, None, :],
        dims=("scen_mc", "seg", "year"),
        coords={"scen_mc": [f"t{i}" for i in range(7)], "seg": [REGION], "year": YEARS},
    )
    levels, gaps = np.linspace(-0.3, 2.6, 30), np.linspace(0, 4.5, 25)
    shares = rng.uniform(0, 0.02, (1, len(levels), len(gaps), 2, 2))
    surge = xr.Dataset(
        {
            "frac_losses": (("seg", "lslr", "rh_diff", "costtype", "adapttype"), shares),
            "lslr_by_seg": (("seg", "lslr"), levels[None]),
            "rh_diff_by_seg": (("seg", "rh_diff"), gaps[None]),
        },
        coords={
            "seg": [REGION],
            "lslr": np.arange(len(levels)),
            "rh_diff": np.arange(len(gaps)),
            "costtype": list(physical.STORM),
            "adapttype": ["retreat", "protect"],
        },
    )
    refa = xr.DataArray([REFA], dims="seg", coords={"seg": [REGION]})
    return inputs, sea, surge, refa


def engine(inputs, sea, surge, refa):
    """pyCIAM's costs (case, costtype, trajectory, year, ssp, iam) and its heights."""
    from pyCIAM.constants import COSTTYPES, SOLVCASES
    from pyCIAM.run import calc_costs

    costs, heights = calc_costs(
        inputs,
        sea,
        surge_lookup=surge,
        elev_chunksize=None,
        min_R_noadapt=refa,
        return_RH_heights=True,
    )
    order = ("case", "costtype", "scen_mc", *SOCIO)
    costs = costs.sel(case=SOLVCASES, costtype=COSTTYPES).squeeze("seg", drop=True)
    heights = heights.sel(case=SOLVCASES).squeeze("seg", drop=True)
    return costs.transpose(*order).values, heights.transpose("case", "scen_mc", "year").values


def priced(exposure, inputs, level, case, q):
    """The six cost types of a case from its quantities: {costtype: (trajectory, *SOCIO)}."""
    ds = inputs.isel(seg=0, drop=True)
    v = {
        name: ds[name].transpose(*SOCIO).values
        for name in ("landrent", "ypc", "vsl", "wetlandservice")
    }
    name, _ = physical.kind(case)
    none = name == physical.NO_ADAPTATION
    mobile = float(ds.mobcapfrac)
    out = {
        "stormCapital": q["storm_capital"],
        "stormPopulation": q["storm_deaths"] * v["vsl"],
        "wetland": q["wetland_lost"] * v["wetlandservice"],
        "inundation": q["land_lost"] * v["landrent"]
        + q["capital_abandoned"] * (1 if none else 1 - float(ds.depr)),
        "relocation": q["people_displaced"]
        * float(ds.movefactor)
        * v["ypc"]
        * (float(ds.reactive_retreat_factor) if none else 1)
        + q["capital_abandoned"]
        * (mobile / (1 - mobile) * float(ds.capmovefactor) + float(ds.democost)),
        "protection": np.zeros(q["height"].shape),
    }
    if name == physical.PROTECT:
        h, before = (x[:, :, None, None] for x in exposure.heights(level, REFA, case))
        fixed, span = float(ds.pcfixedfrac), exposure.span[None, :, None, None]
        wall = fixed / 50 + (1 - fixed) * (h**2 - before**2) / span + float(ds.wall_maintcost) * h
        # the dike's width in m times its length in km is 1000 times its area in km2
        area = 1000 if installed_pyciam() == "pyciam-dike-km2" else 1
        land = float(ds.wall_width2height) * h * v["landrent"] / 2 / area
        out["protection"] = (wall * float(ds.pc) + land) * float(ds.length)
    return out


@needs_project("regional-scc")
def test_each_quantity_times_its_unit_value_is_pyciams_cost(region):
    from pyCIAM.constants import COSTTYPES, SOLVCASES

    inputs, sea, surge, _ = region
    costs, heights = engine(*region)
    exposure = physical.Exposure(inputs, surge)
    level = sea.isel(seg=0, drop=True).transpose("scen_mc", "year").values
    for c, case in enumerate(SOLVCASES):
        best = np.full((sea.sizes["scen_mc"], len(SSPS), len(IAMS)), c)
        q = exposure.chosen(level, REFA, best, SOLVCASES)
        assert set(q) == set(physical.NAMES) == set(physical.UNITS)
        np.testing.assert_array_equal(q["height"][:, :, 0, 0], heights[c])
        mine = priced(exposure, inputs, level, case, q)
        for k, costtype in enumerate(COSTTYPES):
            np.testing.assert_allclose(mine[costtype], costs[c, k], rtol=1e-12, atol=1e-9)
            assert costs[c, k].any() == mine[costtype].any()
    # every type is priced by some case, and the storms reach all but the highest heights
    assert costs.any(axis=(0, 2, 3, 4, 5)).all()


@needs_project("regional-scc")
def test_the_quantities_are_those_of_the_case_each_trajectory_chose(region):
    from pyCIAM.constants import SOLVCASES

    inputs, sea, surge, _ = region
    exposure = physical.Exposure(inputs, surge)
    level = sea.isel(seg=0, drop=True).transpose("scen_mc", "year").values
    rng = np.random.default_rng(5)
    best = rng.integers(0, len(SOLVCASES), (sea.sizes["scen_mc"], len(SSPS), len(IAMS)))
    q = exposure.chosen(level, REFA, best, SOLVCASES)
    for index in np.ndindex(best.shape):
        t, s, i = index
        alone = exposure.chosen(level[[t]], REFA, best[[t]], SOLVCASES)
        for name in physical.NAMES:
            assert q[name].dtype == "float64" and q[name].shape == (7, len(YEARS), 2, 2)
            np.testing.assert_array_equal(q[name][t, :, s, i], alone[name][0, :, s, i])
    # nobody leaves and no land is given up behind a dike, where all the wetland goes
    behind = np.array([c.startswith("protect") for c in SOLVCASES])[best]
    assert not q["people_displaced"][behind[:, None].repeat(len(YEARS), 1)].any()
    assert not q["land_lost"][behind[:, None].repeat(len(YEARS), 1)].any()
    everything = float(inputs.wetland.sum())
    assert (q["wetland_lost"][behind[:, None].repeat(len(YEARS), 1)] == everything).all()


def test_a_case_that_is_not_pyciams_is_refused():
    with pytest.raises(StepError, match="protection is no case"):
        physical.kind("protection")
    assert physical.kind("retreat100") == ("retreat", 100)
    assert physical.kind("noAdaptation") == ("noAdaptation", None)
