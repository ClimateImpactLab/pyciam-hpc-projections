"""The stages of regional-scc, with pyCIAM's model calls replaced by arithmetic
that takes the arguments pyCIAM 1.5.0 does."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from conftest import IAMS, OVERRIDES, SEG_COUNTRY, SEG_IRS, SEGS, SSPS, write_v3

from pyciam_hpc import cli, slurm, stages, trajectories, zarrio
from pyciam_hpc import config as cfg
from pyciam_hpc.config import ConfigError
from pyciam_hpc.paths import Step
from pyciam_hpc.stages import physical
from pyciam_hpc.stages.adapt import AsComputed

UNIQUE_SEGS = sorted(set(SEGS))
MODEL_YEARS = np.arange(2005, 2031)
CASES = 10
# year, batch, slr of the bin map: one pair twice, two pairs with one sample, an empty bin
BINMAP = {
    "scenario": [
        [["ssp2_wf_1", "ssp5_wf_2"], ["ssp2_wf_1", ""]],
        [["ssp5_wf_2", "ssp1_wf_1"], ["ssp2_wf_1", "ssp5_wf_2"]],
    ],
    "sample": [[[7, 3], [7, 0]], [[3, 12], [5, 7]]],
}
TRAJECTORIES = [
    ("ncc_ar6", 3), ("ncc_ar6", 5), ("ncc_ar6", 7), ("ncc_ar6", 12),
    ("ssp1_wf_1", 12), ("ssp2_wf_1", 5), ("ssp2_wf_1", 7), ("ssp5_wf_2", 3), ("ssp5_wf_2", 7),
]  # fmt: skip


def refa_height(seg):
    return int(seg[-1]) / 4


def get_refa(segs, econ_input_path, slr_input_path, params, **kwargs):
    """pyCIAM.run.get_refA of 1.5.0: a dataset by segment, nothing written."""
    assert kwargs["quantile"] == 0.5 and kwargs["eps"] == 1 and kwargs["mc_dim"] == "sample"
    assert kwargs["storage_options"] is None and "output_path" not in kwargs
    assert set(segs) <= set(xr.open_zarr(econ_input_path, chunks=None).seg.values)
    assert params["refA_scenario_selectors"] == {"ssp": "SSP2", "iam": "IIASA"}
    for path in (slr_input_path, kwargs["surge_input_path"]):
        xr.open_zarr(path, chunks=None)
    heights = np.array([refa_height(seg) for seg in segs])
    if kwargs.get("nulls"):
        heights[0] = np.nan
    return xr.Dataset(
        {"refA": ("seg", heights), "case": ("seg", np.arange(len(segs), dtype="uint8"))},
        coords={"seg": np.array(segs, dtype=object)},
    )


def cost(case, costtype, region, name, year, ssp, iam):
    """A cost that is never whole in float32, with a least-cost case that moves from
    cell to cell and never ties. The two storm costs, the last types, rank the cases
    in another order than the rest, so rescaling them can change the choice."""
    cell = SEG_IRS.index(region) * 5 + sum(map(ord, name)) + SSPS.index(ssp) * 3 + IAMS.index(iam)
    rank = (case * 37 + cell * 11) % 101 if costtype < 4 else (case * 53 + cell * 29) % 97
    level = 1000.0 + rank * 10 + case / 7
    return level * (costtype + 1) / 21 * (1 + (year - 2005) / 100) + 1 / 3


def load_ciam_inputs(econ, slr, params, **kwargs):
    """pyCIAM.io.load_ciam_inputs of 1.5.0, for one region and a list of trajectories."""
    (region,) = kwargs["selectors"][kwargs["seg_var"]]
    assert kwargs["slr_names"] == ["ar6"] and kwargs["mc_dim"] == "sample"
    assert kwargs["quantiles"] is None and kwargs["storage_options"] is None
    assert region in xr.open_zarr(econ, chunks=None).seg_ir.values
    for path in (*slr, kwargs["surge_lookup_store"]):
        xr.open_zarr(path, chunks=None)
    names = [f"{scenario}_{sample}" for scenario, sample in kwargs["scen_mc_filter"]]
    inputs = xr.Dataset(
        {
            "dfact": ("year", (1 / (1 + params["dr"])) ** (MODEL_YEARS - params["npv_start"])),
            "npv_start": params["npv_start"],
        },
        coords={"year": MODEL_YEARS, "seg": [region]},
    )
    sea = xr.DataArray(
        np.zeros((len(names), 1, len(MODEL_YEARS))),
        dims=("scen_mc", "seg", "year"),
        coords={"scen_mc": np.array(names, dtype=object), "seg": [region], "year": MODEL_YEARS},
    )
    return inputs, sea, "the surge lookup"


def calc_costs(inputs, sea, surge_lookup, elev_chunksize, min_R_noadapt):
    """pyCIAM.run.calc_costs: by case and cost type, for the trajectories it is given."""
    from pyCIAM.constants import COSTTYPES, SOLVCASES

    (region,) = inputs.seg.values
    assert surge_lookup == "the surge lookup" and elev_chunksize is None
    # the segment's refA, under the region's name as pyCIAM wants it
    assert list(min_R_noadapt.seg.values) == [region]
    assert min_R_noadapt.values.tolist() == [refa_height("_".join(region.split("_")[:2]))]
    coords = {
        "case": SOLVCASES,
        "costtype": COSTTYPES,
        "seg": [region],
        "scen_mc": sea.scen_mc.values,
        "year": MODEL_YEARS,
        "ssp": SSPS,
        "iam": IAMS,
    }
    out = xr.DataArray(
        np.zeros([len(v) for v in coords.values()]), dims=list(coords), coords=coords
    )
    for index in np.ndindex(out.shape):
        labels = [v[i] for v, i in zip(coords.values(), index, strict=True)]
        out.values[index] = cost(index[0], index[1], *labels[2:])
    return out


@pytest.fixture
def engine(monkeypatch):
    """pyCIAM's functions as the regional-scc stages call them, with arithmetic in place
    of the model. They are looked up when a task runs, so either engine's package takes
    the patch."""
    import pyCIAM.io
    import pyCIAM.run

    monkeypatch.setattr(pyCIAM.run, "get_refA", get_refa)
    monkeypatch.setattr(pyCIAM.io, "load_ciam_inputs", load_ciam_inputs)
    monkeypatch.setattr(pyCIAM.run, "calc_costs", calc_costs)


@pytest.fixture
def staged(regional):
    """Regional run paths with the stores stage 3 reads: segments, and sea level."""

    def make(*args, **kwargs):
        paths = regional(*args, **kwargs)
        for scenario in paths.config.scenarios:
            seg = xr.Dataset(coords={"seg": np.array(UNIQUE_SEGS, dtype=object)})
            if not paths.seg_store(scenario).exists():
                seg.to_zarr(paths.seg_store(scenario), zarr_format=2)
        if not paths.slr("local").exists():
            # not the fill value, which zarr would leave unwritten
            sea = xr.Dataset({name: ("site_id", [1]) for name in ("lsl_msl05", "lsl_ncc_msl05")})
            sea.to_zarr(paths.slr("local"), zarr_format=2)
        if not paths.binmap.exists():
            binmap = xr.Dataset(
                {
                    name: (("year", "batch", "slr"), np.array(values, dtype=dtype))
                    for (name, values), dtype in zip(BINMAP.items(), (object, "int16"), strict=True)
                },
                coords={"year": [2020, 2021], "batch": [0, 1], "slr": [0, 1]},
            )
            levels = np.arange(40, 48, dtype="int16").reshape(2, 2, 2)
            binmap["gsl_msl05"] = (("year", "batch", "slr"), levels, {"units": "mm"})
            binmap.to_zarr(paths.binmap, zarr_format=2)
        return paths

    return make


def step(paths, kind):
    (name,) = [s.name for s in paths.plan() if s.kind == kind and not s.existing]
    return stages.load(paths.config, paths, paths.step(name))


def finish(runner):
    runner.prepare()
    stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert not runner.unfinished()
    return runner


def test_refa_is_one_height_per_segment(staged, engine):
    paths = staged()
    runner = step(paths, "refa")
    runner.prepare()
    # chunks of two segments, a task each
    assert len(runner.grid()) == len(runner.unfinished()) == 2
    stages.run_tasks(runner, runner.shard(1, 2), log=lambda line: None)
    assert [t.index for t in runner.unfinished()] == [(0,)]
    finish(runner)
    refa = xr.open_zarr(runner.store, chunks=None)
    assert refa.refA.dims == ("seg",) and refa.refA.dtype == "float64"
    assert refa.case.dtype == "uint8" and refa.refA.encoding["chunks"] == (2,)
    assert list(refa.seg.values) == UNIQUE_SEGS
    np.testing.assert_array_equal(refa.refA.values, [refa_height(s) for s in UNIQUE_SEGS])
    # the case pyCIAM picked for each segment of a task, as it gave them
    np.testing.assert_array_equal(refa.case.values, [0, 1, 0, 1])


def test_refa_of_a_subset_holds_its_segments(staged, engine):
    paths = staged(subset="pair")
    refa = xr.open_zarr(finish(step(paths, "refa")).store, chunks=None)
    assert list(refa.seg.values) == ["seg_00001", "seg_00003"]
    np.testing.assert_array_equal(refa.refA.values, [0.25, 0.75])


def test_null_refa_is_refused(staged, engine, monkeypatch, capsys):
    import pyCIAM.run

    monkeypatch.setattr(
        pyCIAM.run, "get_refA", lambda *args, **kwargs: get_refa(*args, nulls=True, **kwargs)
    )
    runner = step(staged(), "refa")
    runner.prepare()
    with pytest.raises(stages.StepError):
        stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert "pyCIAM gave 1 null refA" in capsys.readouterr().err
    assert len(runner.unfinished()) == 2


def test_a_scenario_with_its_own_refa_runs_stage_3_twice(staged, engine):
    national = "income-global.climate-local.weights-national_pop_ssp2_iiasa_2010.refa-own"
    paths = staged(["optimal", national])
    names = [s.name for s in paths.plan() if s.kind == "refa"]
    assert names == [
        "refa:income-global.weights-national_pop_ssp2_iiasa_2010",
        "refa:income-local",
    ]
    for name in names:
        refa = xr.open_zarr(finish(stages.load(paths.config, paths, paths.step(name))).store)
        assert refa.sizes == {"seg": 4}


def test_stage_3_of_the_other_engine_is_not_offered(staged):
    paths = staged()
    assert type(step(paths, "refa")).__name__ == "MedianRefa"
    stray = Step(3, "refa:income-local", {}, {"refa": paths.stores / "x.zarr"})
    assert type(stages.load(paths.config, paths, stray)).__module__.endswith("refa_median")


def test_trajectories_are_each_pair_once_and_every_sample_without_climate_change(staged):
    paths = staged()
    found = trajectories.from_binmap(paths.binmap, "ncc_ar6", "sample")
    assert list(found) == TRAJECTORIES and found.names == ["scenario", "sample"]
    assert trajectories.names(found)[:2] == ["ncc_ar6_3", "ncc_ar6_5"]
    first = trajectories.from_binmap(paths.binmap, "ncc_ar6", "sample", years=(2020,))
    assert list(first) == [("ncc_ar6", 3), ("ncc_ar6", 7), ("ssp2_wf_1", 7), ("ssp5_wf_2", 3)]
    with pytest.raises(ConfigError, match=r"subset.years: \[1999\] are not years of"):
        trajectories.from_binmap(paths.binmap, "ncc_ar6", "sample", years=(1999, 2020))
    second = trajectories.from_binmap(paths.binmap, "ncc_ar6", "sample", batches=(1,))
    assert list(second) == [
        ("ncc_ar6", 5), ("ncc_ar6", 7), ("ssp2_wf_1", 5), ("ssp2_wf_1", 7), ("ssp5_wf_2", 7),
    ]  # fmt: skip
    with pytest.raises(ConfigError, match=r"subset.batches: \[4\] are not batches of"):
        trajectories.from_binmap(paths.binmap, "ncc_ar6", "sample", batches=(1, 4))
    assert trajectories.batch_names(paths.binmap) == ["batch0", "batch1"]
    assert trajectories.batch_names(paths.binmap, (1,)) == ["batch1"]


def test_the_plan_of_a_project_with_trajectories(staged):
    paths = staged()
    scenario = paths.config.scenarios[0]
    names = [(s.stage, s.name) for s in paths.plan()]
    assert names == [
        (1, "slr"),
        (1, "slr-ncc"),
        (1, "binmap"),
        (2, "sliiders:income-local"),
        (2, "sliiders-seg:income-local"),
        (3, "refa:income-local"),
        (4, f"adapt:{scenario.id}"),
        (6, f"aggregate:{scenario.id}"),
        (7, f"percapita:{scenario.id}"),
        (7, "combine"),
        (7, "gmsl"),
    ]
    adapt = paths.step(f"adapt:{scenario.id}")
    assert paths.step("binmap").existing and adapt.reads["binmap"] == paths.binmap
    assert dict(adapt.writes) == {scenario.id: paths.stores / "runs" / scenario.id / "costs.zarr"}
    elsewhere = staged(existing=[f"adapt:{scenario.id}=/somewhere/costs.zarr"])
    assert elsewhere.step(f"adapt:{scenario.id}").existing
    assert str(elsewhere.adapted(scenario)) == "/somewhere/costs.zarr"


def expected(paths, regions, pairs):
    """Costs without adaptation and of the least-cost case, and that case, for the
    regions of one segment, worked out cell by cell."""
    from pyCIAM.constants import COSTTYPES

    years = list(paths.config.output.years)
    dfact = (1 / (1 + 0.02)) ** (MODEL_YEARS - 2005)
    names = [f"{scenario}_{sample}" for scenario, sample in pairs]
    shape = (len(names), len(SSPS), len(IAMS))
    costs = np.zeros((len(regions), 2, len(years), *shape), "float32")
    optimal = np.zeros(shape, "uint8")
    for t, name in enumerate(names):
        for s, ssp in enumerate(SSPS):
            for i, iam in enumerate(IAMS):
                npv = np.zeros(CASES, "float32")
                totals = {}
                for region in regions:
                    for case in range(CASES):
                        by_year = np.array(
                            [
                                [cost(case, k, region, name, y, ssp, iam) for y in MODEL_YEARS]
                                for k in range(len(COSTTYPES))
                            ]
                        )
                        # NPV is stored in float32, and the regions are added in it
                        npv[case] += np.float32((by_year.sum(axis=0) * dfact).sum())
                        total = np.float32(0)
                        for k in range(len(COSTTYPES)):
                            total = total + by_year[k].astype("float32")
                        totals[region, case] = total
                npv[0] -= np.float32(1)
                best = int(np.argmin(npv))
                optimal[t, s, i] = best
                for r, region in enumerate(regions):
                    at = [list(MODEL_YEARS).index(y) for y in years]
                    costs[r, 0, :, t, s, i] = totals[region, 0][at]
                    costs[r, 1, :, t, s, i] = totals[region, best][at]
    return costs, optimal


def test_a_task_decides_a_whole_segment_and_keeps_two_cases(staged, engine):
    paths = staged(overrides=["trajectories.chunk=4", "trajectories.batch=3"])
    finish(step(paths, "refa"))
    step(paths, "sliiders").run()
    runner = step(paths, "adapt")
    runner.prepare()
    grid = runner.grid()
    # four segments by three chunks of the nine trajectories
    assert grid.shape == (4, 3) and len(runner.unfinished()) == 12
    second = grid.task((1, 0))
    assert second.region == {"seg_ir": slice(1, 3), "scen_mc": slice(0, 4)}
    # what its time follows: its two regions by its four trajectories, in thousands
    assert runner.weight(second) == 2 * 4 / 1000
    assert runner.weight(grid.task((0, 2))) == 1 * 1 / 1000
    # and what its memory follows: its regions
    assert (runner.size(second), runner.size(grid.task((0, 2)))) == (2, 1)
    stages.run_tasks(runner, [second], log=lambda line: None)
    assert len(runner.unfinished()) == 11
    finish(runner)

    out = xr.open_zarr(paths.adapted(paths.config.scenarios[0]), chunks=None)
    assert out.costs.dims == ("seg_ir", "case", "year", "scen_mc", "ssp", "iam")
    assert out.costs.dtype == "float32" and out.optimal_case.dtype == "uint8"
    assert out.costs.encoding["chunks"][0] == 1 and out.costs.encoding["chunks"][3] == 4
    assert list(out.seg_ir.values) == SEG_IRS
    assert list(out.case.values) == ["noAdaptation", "optimalfixed"]
    assert list(out.year.values) == list(paths.config.output.years)
    assert list(out.scen_mc.values) == [f"{a}_{b}" for a, b in TRAJECTORIES]
    assert list(out.scenario.values) == [a for a, _ in TRAJECTORIES]
    assert list(out["sample"].values) == [b for _, b in TRAJECTORIES]
    pairs = pd.MultiIndex.from_tuples(TRAJECTORIES)
    seen = set()
    for seg in UNIQUE_SEGS:
        regions = [r for r, s in zip(SEG_IRS, SEGS, strict=True) if s == seg]
        costs, optimal = expected(paths, regions, pairs)
        np.testing.assert_array_equal(out.costs.sel(seg_ir=regions).values, costs)
        for region in regions:
            np.testing.assert_array_equal(out.optimal_case.sel(seg_ir=region).values, optimal)
        seen |= set(optimal.ravel().tolist())
    # the stand-in's least-cost case moves about, and is not always the first
    assert len(seen) > 3
    # the two regions of seg_00002 share its case, which neither would pick alone
    alone = [expected(paths, [r], pairs)[1] for r in SEG_IRS[1:3]]
    together = out.optimal_case.sel(seg_ir=SEG_IRS[1]).values
    assert (alone[0] != together).any() and (alone[1] != together).any()


def test_cases_a_float32_unit_apart_fall_to_the_npv_added_one_region_after_another():
    # three regions of a segment, six cases and two socioeconomic paths: no adaptation and
    # the last case are within a float32 unit, 32 dollars here
    npv = np.full((3, 6, 2), 2e8, "float32")
    npv[:, 0, 0], npv[:, 5, 0] = [322933664, 50000000, 40000004], [322933632, 50000012, 40000008]
    npv[:, 0, 1], npv[:, 5, 1] = [302246336, 50000000, 40000012], [302246272, 50000020, 40000024]
    # added exactly and then cast, the two tie under the first path, which goes to no
    # adaptation, and the last case is the lower under the second
    exact = npv.sum(axis=0, dtype="float64").astype("float32")
    exact[0] -= np.float32(1)
    assert exact[[0, 5]].tolist() == [[412933664, 392246336], [412933664, 392246304]]
    assert exact.argmin(axis=0).tolist() == [0, 5]
    # one region after another in float32 it is the other way round
    total = stages.in_turn(npv, axis=0)
    total[0] -= np.float32(1)
    assert total[[0, 5]].tolist() == [[412933664, 392246336], [412933632, 392246336]]
    assert AsComputed().least_cost(npv).tolist() == [5, 0]


def early(year=2020):
    """A subset of two segments and the trajectories of one year of the bin map."""
    text = f'[subset]\nname = "early"\nsegments = ["seg_00003", "seg_00001"]\nyears = [{year}]\n'
    (cfg.CONFIG_DIR / "subsets" / "early.toml").write_text(text)
    return "early"


def test_a_subset_runs_its_segments_and_the_trajectories_of_its_years(staged, engine):
    paths = staged(subset=early(), overrides=["trajectories.chunk=4"])
    finish(step(paths, "refa"))
    step(paths, "sliiders").run()
    finish(step(paths, "adapt"))
    out = xr.open_zarr(paths.adapted(paths.config.scenarios[0]), chunks=None)
    assert list(out.seg_ir.values) == [SEG_IRS[0], SEG_IRS[3]]
    assert list(out.scen_mc.values) == ["ncc_ar6_3", "ncc_ar6_7", "ssp2_wf_1_7", "ssp5_wf_2_3"]
    costs, _ = expected(paths, [SEG_IRS[3]], pd.MultiIndex.from_tuples(TRAJECTORIES[::2][:1]))
    np.testing.assert_array_equal(
        out.costs.sel(seg_ir=[SEG_IRS[3]], scen_mc=["ncc_ar6_3"]).values, costs
    )


def expected_rescaled(paths, regions, pairs):
    """The same for storm costs as if rho had stayed at its 2000-2014 mean, as the runs
    this reproduces worked it out from what they had stored in float32."""
    from pyCIAM.constants import COSTTYPES

    storm = [COSTTYPES.index(t) for t in ("stormCapital", "stormPopulation")]
    rho = xr.open_zarr(paths.input("sliiders_ir"), chunks=None).rho.load()
    years = list(paths.config.output.years)
    at = [list(MODEL_YEARS).index(y) for y in years]
    dfact = (1 / (1 + 0.02)) ** (MODEL_YEARS - 2005)
    names = [f"{scenario}_{sample}" for scenario, sample in pairs]
    shape = (len(names), len(SSPS), len(IAMS))
    costs = np.zeros((len(regions), 2, len(years), *shape), "float32")
    optimal = np.zeros(shape, "uint8")
    for t, name in enumerate(names):
        for s, ssp in enumerate(SSPS):
            for i, iam in enumerate(IAMS):
                npv = np.zeros(CASES, "float64")
                totals = {}
                for region in regions:
                    mine = rho.sel(country=SEG_COUNTRY[SEG_IRS.index(region)], ssp=ssp, iam=iam)
                    mean = float(mine.sel(year=slice(2000, 2014)).mean())
                    ratio = (1 - mean) / (1 - mine.sel(year=MODEL_YEARS).values)
                    for case in range(CASES):
                        exact = np.array(
                            [
                                [cost(case, k, region, name, y, ssp, iam) for y in MODEL_YEARS]
                                for k in range(len(COSTTYPES))
                            ]
                        )
                        stored = exact.astype("float32")
                        storms = stored[storm[0]] + stored[storm[1]]
                        delta = 0.0
                        for y in range(len(MODEL_YEARS)):
                            delta += (float(storms[y]) * (ratio[y] - 1)) * dfact[y]
                        npv[case] += float(np.float32((exact.sum(axis=0) * dfact).sum())) + delta
                        total = np.zeros(len(MODEL_YEARS))
                        for k in range(len(COSTTYPES)):
                            total += stored[k] * ratio if k in storm else stored[k]
                        totals[region, case] = total.astype("float32")
                npv[0] -= 1
                best = int(np.argmin(npv))
                optimal[t, s, i] = best
                for r, region in enumerate(regions):
                    costs[r, 0, :, t, s, i] = totals[region, 0][at]
                    costs[r, 1, :, t, s, i] = totals[region, best][at]
    return costs, optimal


def test_a_rescaled_scenario_is_written_by_the_task_of_the_one_it_starts_from(staged, engine):
    paths = staged(["optimal", "fixedadapt"], overrides=["trajectories.chunk=9"])
    optimal, fixed = paths.config.scenarios
    # a rho that jumps in 2005, by country: its 2000-2014 mean is well below it from then
    # on, so holding it there multiplies the storm costs several times
    source = xr.open_zarr(paths.input("sliiders_ir"), chunks=None).load()
    late = 0.95 - xr.DataArray(np.arange(4) / 50, dims="country")
    source["rho"] = xr.where(source.year < 2005, 0.1, late) + 0 * source.rho
    write_v3(source, paths.input("sliiders_ir"), mode="w")
    assert fixed.method == "rescale" and fixed.base == optimal
    names = [s.name for s in paths.plan()]
    # one pass of the model, and no income store of its own for the rescaled scenario
    assert [n for n in names if n.startswith("adapt:")] == [f"adapt:{optimal.id}"]
    assert [n for n in names if n.startswith("sliiders:")] == ["sliiders:income-local"]
    adapt = paths.step(f"adapt:{optimal.id}")
    assert dict(adapt.writes) == {s.id: paths.adapted(s) for s in (fixed, optimal)}
    finish(step(paths, "refa"))
    step(paths, "sliiders").run()
    runner = finish(step(paths, "adapt"))
    assert len(runner.targets()) == 4 and len(runner.grid()) == 4

    pairs = pd.MultiIndex.from_tuples(TRAJECTORIES)
    plain = xr.open_zarr(paths.adapted(optimal), chunks=None)
    rescaled = xr.open_zarr(paths.adapted(fixed), chunks=None)
    moved = 0
    for seg in UNIQUE_SEGS:
        regions = [r for r, s in zip(SEG_IRS, SEGS, strict=True) if s == seg]
        costs, case = expected(paths, regions, pairs)
        np.testing.assert_array_equal(plain.costs.sel(seg_ir=regions).values, costs)
        costs, other = expected_rescaled(paths, regions, pairs)
        np.testing.assert_array_equal(rescaled.costs.sel(seg_ir=regions).values, costs)
        np.testing.assert_array_equal(rescaled.optimal_case.sel(seg_ir=regions[0]).values, other)
        moved += int((case != other).sum())
    # costs without adaptation are rescaled too, and some segments change their case
    assert (rescaled.costs.sel(case="noAdaptation") != plain.costs.sel(case="noAdaptation")).any()
    assert moved > 0


def test_a_rescaled_scenario_alone_still_takes_one_pass(staged, engine):
    paths = staged(["fixedadapt"], overrides=["trajectories.chunk=9"])
    (fixed,) = paths.config.scenarios
    assert f"adapt:{fixed.base.id}" in [s.name for s in paths.plan()]
    finish(step(paths, "refa"))
    step(paths, "sliiders").run()
    runner = finish(step(paths, "adapt"))
    assert list(runner.stores) == [fixed] and paths.adapted(fixed).exists()
    assert not paths.adapted(fixed.base).exists()


def test_every_case_is_kept_for_the_segments_named(staged, engine):
    from pyCIAM.constants import COSTTYPES, SOLVCASES

    paths = staged(overrides=['debug.segments=["seg_00002"]', "trajectories.chunk=9"])
    scenario = paths.config.scenarios[0]
    adapt = paths.step(f"adapt:{scenario.id}")
    assert adapt.writes["every-case"] == paths.every_case(scenario)
    finish(step(paths, "refa"))
    step(paths, "sliiders").run()
    runner = finish(step(paths, "adapt"))
    assert len(runner.targets()) == 2
    kept = xr.open_zarr(paths.every_case(scenario), chunks=None)
    assert list(kept.seg_ir.values) == SEG_IRS[1:3]
    assert kept.costs.dims == ("seg_ir", "case", "costtype", "year", "scen_mc", "ssp", "iam")
    assert kept.costs.dtype == "float32" and kept.npv.dtype == "float32"
    assert list(kept.case.values) == list(SOLVCASES) and list(kept.year.values) == list(MODEL_YEARS)
    name, region = "ssp2_wf_1_7", SEG_IRS[2]
    dfact = (1 / (1 + 0.02)) ** (MODEL_YEARS - 2005)
    for case in (0, 4, 9):
        exact = np.array(
            [
                [cost(case, k, region, name, y, "SSP3", "OECD") for y in MODEL_YEARS]
                for k in range(len(COSTTYPES))
            ]
        )
        cell = {"seg_ir": region, "scen_mc": name, "ssp": "SSP3", "iam": "OECD"}
        found = kept.isel(case=case).sel(cell)
        np.testing.assert_array_equal(found.costs.values, exact.astype("float32"))
        np.testing.assert_allclose(float(found.npv), (exact.sum(axis=0) * dfact).sum(), rtol=1e-6)
    # the results are those of a run that keeps nothing more
    out = xr.open_zarr(paths.adapted(scenario), chunks=None)
    costs, _ = expected(paths, SEG_IRS[1:3], pd.MultiIndex.from_tuples(TRAJECTORIES))
    np.testing.assert_array_equal(out.costs.sel(seg_ir=SEG_IRS[1:3]).values, costs)

    elsewhere = staged(overrides=['debug.segments=["seg_00009"]'])
    with pytest.raises(ConfigError, match=r"debug\.segments: seg_00009 not in the run"):
        step(elsewhere, "adapt").templates()


class Shown:
    """physical.Exposure with arithmetic in place of the model: a quantity says which it
    is, the region, the case chosen and the year."""

    def __init__(self, inputs, surge):
        (self.region,) = inputs.seg.values
        assert surge == "the surge lookup"

    def chosen(self, level, refa, best, cases):
        from pyCIAM.constants import SOLVCASES

        assert refa == refa_height("_".join(self.region.split("_")[:2]))
        assert level.shape == (len(best), len(MODEL_YEARS)) and list(cases) == SOLVCASES
        return {name: shown(name, self.region, best) for name in physical.NAMES}


def shown(name, region, best, years=MODEL_YEARS):
    """(trajectory, year, ssp, iam), whole numbers that float32 holds."""
    which = (physical.NAMES.index(name) + 1) * 1e6 + SEG_IRS.index(region) * 1e5
    return which + best[:, None] * 1e3 + (np.asarray(years) - 2000.0)[None, :, None, None]


def test_the_quantities_of_the_chosen_case_go_beside_the_costs(staged, engine, monkeypatch):
    monkeypatch.setattr(physical, "Exposure", Shown)
    wanted = ["storm_deaths", "land_lost", "height"]
    overrides = ["trajectories.chunk=4", "trajectories.batch=3", f"output.physical={wanted}"]
    paths = staged(scenarios=("optimal", "fixedadapt"), overrides=overrides)
    local, own = paths.config.scenarios
    assert paths.physical(own) == paths.stores / "runs" / own.id / "physical.zarr"
    runner = adapted(paths)
    assert {t.store for t in runner.targets()} >= {paths.physical(local), paths.physical(own)}
    years = [2010, 2020]
    for scenario in (local, own):
        costs = xr.open_zarr(paths.adapted(scenario), chunks=None)
        out = xr.open_zarr(paths.physical(scenario), chunks=None)
        assert sorted(out.data_vars) == sorted(wanted) and out.height.attrs == {"units": "m"}
        assert out.height.dims == ("seg_ir", "year", "scen_mc", "ssp", "iam")
        assert out.height.dtype == "float32" and list(out.scen_mc.values) == list(costs.scen_mc)
        assert list(out.scenario.values) == [a for a, _ in TRAJECTORIES]
        rho = xr.open_zarr(paths.ir_store(local), chunks=None).rho
        for i, region in enumerate(SEG_IRS):
            best = costs.optimal_case.isel(seg_ir=i).values
            for name in wanted:
                expected = shown(name, region, best, years)
                if scenario is own and name == "storm_deaths":
                    mine = rho.sel(country=SEG_COUNTRY[i]).transpose("year", "ssp", "iam")
                    early = 1 - mine.sel(year=slice(2000, 2014)).mean("year")
                    factor = (early / (1 - mine.sel(year=years))).transpose("year", "ssp", "iam")
                    expected = expected * factor.values[None]
                np.testing.assert_array_equal(
                    out[name].isel(seg_ir=i).transpose("scen_mc", "year", "ssp", "iam").values,
                    expected.astype("float32"),
                )


def test_the_quantities_keep_the_years_the_costs_keep(staged, engine, monkeypatch):
    monkeypatch.setattr(physical, "Exposure", Shown)
    overrides = [
        "trajectories.chunk=4",
        "trajectories.batch=3",
        "output.years=[2010, 2020, 2021]",
        'output.physical=["people_displaced"]',
        'trajectories.keep="bins"',
        'trajectories.whole=["IR_2"]',
    ]
    paths = staged(overrides=overrides)
    scenario = paths.config.scenarios[0]
    adapted(paths)
    costs = xr.open_zarr(paths.adapted(scenario), chunks=None)
    out = xr.open_zarr(paths.physical(scenario), chunks=None).people_displaced
    for i, region in enumerate(SEG_IRS):
        expected = shown("people_displaced", region, costs.optimal_case.isel(seg_ir=i).values)
        expected = expected[:, np.isin(MODEL_YEARS, [2010, 2020, 2021])].astype("float32")
        mine = out.isel(seg_ir=i).transpose("scen_mc", "year", "ssp", "iam").values
        kept = ~np.isnan(costs.costs.isel(seg_ir=i, case=0).transpose("scen_mc", "year", ...))
        assert kept.all() == region.endswith("IR_2") and kept.any()
        np.testing.assert_array_equal(mine, np.where(kept, expected, np.nan))


def test_a_quantity_without_a_name_is_refused(staged):
    with pytest.raises(ConfigError, match="depth not among storm_deaths"):
        staged(overrides=['output.physical=["depth", "height"]'])


def adapted(paths):
    """Stages 2 to 5 of a staged run."""
    finish(step(paths, "refa"))
    step(paths, "sliiders").run()
    return finish(step(paths, "adapt"))


def test_regions_add_their_seg_ir_one_after_another(staged, engine):
    paths = staged(overrides=["trajectories.chunk=9"])
    scenario = paths.config.scenarios[0]
    adapted(paths)
    assert f"aggregate:{scenario.id}" in [s.name for s in paths.plan()]
    runner = finish(step(paths, "aggregate"))
    assert type(runner).__name__ == "Regions" and dict(runner.step.writes) == {
        "final": paths.final(scenario)
    }
    costs = xr.open_zarr(paths.adapted(scenario), chunks=None).costs
    final = xr.open_zarr(paths.final(scenario), chunks=None)
    assert final.costs.dims == ("impact_region", "case", "year", "scen_mc", "ssp", "iam")
    assert final.costs.dtype == "float32" and final.costs.encoding["chunks"][0] == 2
    # in the order the IR store first names them
    assert list(final.impact_region.values) == ["IR_1", "IR_2", "IR_3"]
    assert list(final.scenario.values) == [a for a, _ in TRAJECTORIES]
    assert final.attrs == {"dollar_year": 2019}
    members = {"IR_1": [0, 1], "IR_2": [2], "IR_3": [3, 4]}
    for region, positions in members.items():
        total = costs.isel(seg_ir=positions[0]).values
        for i in positions[1:]:
            total = total + costs.isel(seg_ir=i).values
        assert total.dtype == "float32"
        np.testing.assert_array_equal(final.costs.sel(impact_region=region).values, total)


def test_regions_add_the_quantities_of_their_seg_ir(staged, engine, monkeypatch):
    monkeypatch.setattr(physical, "Exposure", Shown)
    wanted = list(physical.NAMES)
    paths = staged(overrides=["trajectories.chunk=9", f"output.physical={wanted}"])
    scenario = paths.config.scenarios[0]
    adapted(paths)
    runner = finish(step(paths, "aggregate"))
    assert paths.found(scenario) == paths.outputs / f"{scenario.id}_physical.zarr"
    assert dict(runner.step.writes) == {
        "final": paths.final(scenario),
        "physical": paths.found(scenario),
    }
    by_seg = xr.open_zarr(paths.physical(scenario), chunks=None).load()
    case = xr.open_zarr(paths.adapted(scenario), chunks=None).optimal_case.load()
    econ = xr.open_zarr(paths.ir_store(scenario), chunks=None)
    out = xr.open_zarr(paths.found(scenario), chunks=None)
    assert out.storm_deaths.dims == ("impact_region", "year", "scen_mc", "ssp", "iam")
    assert out.dike_height.attrs == {"units": "m"} and out.attrs == {"dollar_year": 2019}
    assert set(out.data_vars) == {
        *(set(wanted) - {"people_displaced", "height"}),
        *("people_displaced_planned", "people_displaced_reactive"),
        *("protected_coast", "retreated_coast", "dike_height", "coast_length", "capital_exposed"),
    }
    assert list(out.impact_region.values) == ["IR_1", "IR_2", "IR_3"]
    length = econ.length.values
    capital = econ.K_2014.sum("elev") * econ.K_scale.sel(country=econ.seg_country)
    capital = capital.sel(year=out.year.values).transpose("seg_ir", "year", "ssp", "iam").values
    for region, positions in {"IR_1": [0, 1], "IR_2": [2], "IR_3": [3, 4]}.items():
        mine = out.sel(impact_region=region)
        # pyCIAM's cases: none, four that protect, five that retreat
        chosen = [case.isel(seg_ir=i).values[None] for i in positions]
        parts = {name: [by_seg[name].isel(seg_ir=i).values for i in positions] for name in wanted}
        for name in (
            "storm_deaths",
            "storm_capital",
            "capital_abandoned",
            "land_lost",
            "wetland_lost",
        ):
            total = sum(parts[name][1:], parts[name][0])
            assert total.dtype == "float32"
            np.testing.assert_array_equal(mine[name].values, total)
        people = list(zip(parts["people_displaced"], chosen, strict=True))
        planned = sum(p * (c >= 5) for p, c in people)
        reactive = sum(p * (c == 0) for p, c in people)
        np.testing.assert_allclose(mine.people_displaced_planned.values, planned, rtol=1e-6)
        np.testing.assert_allclose(mine.people_displaced_reactive.values, reactive, rtol=1e-6)
        assert planned.any() and reactive.any()
        behind = [(c >= 1) & (c <= 4) for c in chosen]
        coast = sum(length[i] * b for i, b in zip(positions, behind, strict=True))
        coast = np.broadcast_to(coast, mine.protected_coast.shape)
        np.testing.assert_allclose(mine.protected_coast.values, coast, rtol=1e-6)
        away = sum(length[i] * (c >= 5) for i, c in zip(positions, chosen, strict=True))
        np.testing.assert_allclose(
            mine.retreated_coast.values, np.broadcast_to(away, coast.shape), rtol=1e-6
        )
        height = sum(
            h * length[i] * b for h, i, b in zip(parts["height"], positions, behind, strict=True)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            height = np.where(coast > 0, height / coast, np.nan)
        assert np.isnan(height).any() and np.isfinite(height).any()
        np.testing.assert_allclose(mine.dike_height.values, height, rtol=1e-6)
        assert mine.coast_length.item() == pytest.approx(length[positions].sum())
        np.testing.assert_allclose(mine.capital_exposed.values, capital[positions].sum(axis=0))


def test_a_final_holds_the_regions_a_run_covers_in_full(staged, engine):
    text = '[subset]\nname = "west"\nsegments = ["seg_00001", "seg_00002"]\n'
    (cfg.CONFIG_DIR / "subsets" / "west.toml").write_text(text)
    paths = staged(subset="west", overrides=["trajectories.chunk=9"])
    adapted(paths)
    final = xr.open_zarr(finish(step(paths, "aggregate")).store, chunks=None)
    assert list(final.impact_region.values) == ["IR_1", "IR_2"]


def test_a_run_that_covers_no_region_in_full_has_no_final(staged, engine):
    # seg_00001 leaves IR_1 without seg_00002's part, and seg_00003 IR_3 without seg_00004's
    paths = staged(subset="pair", overrides=["trajectories.chunk=9"])
    adapted(paths)
    with pytest.raises(stages.StepError, match="covers no impact region in full"):
        step(paths, "aggregate").templates()


def test_regions_wait_for_every_seg_ir(staged, engine, capsys):
    paths = staged(overrides=["trajectories.chunk=9"])
    finish(step(paths, "refa"))
    step(paths, "sliiders").run()
    adapt = step(paths, "adapt")
    adapt.prepare()
    stages.run_tasks(adapt, adapt.grid().tasks()[:3], log=lambda line: None)
    runner = step(paths, "aggregate")
    runner.prepare()
    with pytest.raises(stages.StepError):
        stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert "stages 4 and 5 have not written seg_00004_IR_3" in capsys.readouterr().err
    assert len(runner.unfinished()) == 1


def test_finals_in_the_dollars_of_the_output_year(staged, engine):
    plain = staged(overrides=["trajectories.chunk=9"])
    adapted(plain)
    # read now: the second run writes its final in the same place
    base = xr.open_zarr(finish(step(plain, "aggregate")).store, chunks=None).load()
    paths = staged(overrides=["trajectories.chunk=9", "dollars.output_year=2025"])
    runner = step(paths, "aggregate")
    runner.prepare(overwrite=True)
    stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    later = xr.open_zarr(runner.store, chunks=None)
    factor = later.attrs["deflator_factor"]
    assert later.attrs["dollar_year"] == 2025 and factor > 1
    np.testing.assert_array_equal(
        later.costs.values, (base.costs.values.astype("float64") * factor).astype("float32")
    )


def test_a_segment_without_refa_is_refused(staged, engine, capsys):
    paths = staged()
    step(paths, "sliiders").run()
    refa = step(paths, "refa")
    refa.prepare()
    stages.run_tasks(refa, [refa.grid().task((0,))], log=lambda line: None)
    runner = step(paths, "adapt")
    runner.prepare()
    with pytest.raises(stages.StepError):
        stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert "refA is not written for seg_00003" in capsys.readouterr().err
    # the segments of the first refA task ran
    assert {t.index[0] for t in runner.unfinished()} == {2, 3}


def test_years_of_a_bin_map_need_one(run):
    with pytest.raises(
        ConfigError, match=r"subset\.years and subset\.batches are years and batches"
    ):
        run(subset=early())


HIERIDS = {1: "AAA.1", 2: "BBB.2", 3: "CCC.3"}
MODELS = ["IIASA GDP", "OECD Env-Growth"]


@pytest.fixture
def peopled(staged):
    """Staged run paths with a population for IR_1 and IR_3 and the regions' names."""

    def make(*args, **kwargs):
        paths = staged(*args, **kwargs)
        if not paths.input("population").exists():
            rng = np.random.default_rng(3)
            people = rng.uniform(1e3, 1e5, (len(SSPS), 2, len(MODELS), 3)).astype("float32")
            # nobody lives in CCC.3 under SSP3 of the second model in 2021
            people[1, 1, 1, 1] = 0
            population = xr.Dataset(
                {"pop": (("ssp", "region", "model", "year"), people)},
                coords={
                    "ssp": SSPS,
                    "region": np.array(["AAA.1", "CCC.3"], dtype=object),
                    "model": np.array(MODELS, dtype=object),
                    "year": [2020, 2021, 2022],
                },
            )
            population.to_zarr(paths.input("population"), zarr_format=2)
            names = pd.DataFrame(
                {"hierid": HIERIDS.values()}, index=pd.Index(HIERIDS, name="gadmid")
            )
            names.to_parquet(paths.input("region_names"))
        return paths

    return make


def per_capita(final, binmap, population, region, hierid, years):
    """histclim and delta of one region, cell by cell as the script this follows."""
    costs = final.costs.sel(impact_region=region, case="optimalfixed", year=years)
    costs = costs.transpose("year", "scen_mc", "ssp", "iam").values
    people = (
        population["pop"].sel(region=hierid, year=years).transpose("ssp", "model", "year").values
    )
    position = {name: i for i, name in enumerate(final.scen_mc.values)}
    shape = (len(years), binmap.sizes["batch"], binmap.sizes["slr"], len(MODELS), len(SSPS))
    histclim, delta = (np.full(shape, np.nan, dtype="float32") for _ in range(2))
    for y, year in enumerate(years):
        for b in range(shape[1]):
            for g in range(shape[2]):
                scenario = str(binmap.scenario.sel(year=year).values[b, g])
                sample = int(binmap["sample"].sel(year=year).values[b, g])
                if not scenario:
                    continue
                changed, same = position[f"{scenario}_{sample}"], position[f"ncc_ar6_{sample}"]
                for s in range(len(SSPS)):
                    for m in range(len(MODELS)):
                        pop = people[s, m, y]
                        if pop > 0:
                            histclim[y, b, g, m, s] = costs[y, same, s, m] / pop
                            delta[y, b, g, m, s] = (
                                costs[y, changed, s, m] - costs[y, same, s, m]
                            ) / pop
    return histclim, delta


def to_finals(paths):
    adapted(paths)
    for s in [s for s in paths.plan() if s.kind == "aggregate"]:
        finish(stages.load(paths.config, paths, s))


def test_per_capita_damages_by_bin(peopled, engine):
    paths = peopled(overrides=["trajectories.chunk=9", "output.years=[2020, 2021]"])
    scenario = paths.config.scenarios[0]
    to_finals(paths)
    runner = finish(step(paths, "percapita"))
    assert runner.step.reads["population"] == paths.input("population")
    out = xr.open_zarr(paths.percapita(scenario), chunks=None)
    assert out.histclim.dims == ("region", "year", "batch", "slr", "model", "ssp")
    assert out.delta.dtype == "float32" and out.attrs["units"] == "USD per capita"
    assert out.attrs["dollar_year"] == 2019
    # IR_2 has no population in the store, and is left out
    assert list(out.region.values) == ["AAA.1", "CCC.3"]
    assert list(out.year.values) == [2020, 2021] and list(out.batch.values) == ["batch0", "batch1"]
    assert list(out.model.values) == MODELS and list(out.ssp.values) == SSPS
    final = xr.open_zarr(paths.final(scenario), chunks=None)
    binmap = xr.open_zarr(paths.binmap, chunks=None)
    population = xr.open_zarr(paths.input("population"), chunks=None)
    for region, hierid in (("IR_1", "AAA.1"), ("IR_3", "CCC.3")):
        histclim, delta = per_capita(final, binmap, population, region, hierid, [2020, 2021])
        np.testing.assert_array_equal(out.histclim.sel(region=hierid).values, histclim)
        np.testing.assert_array_equal(out.delta.sel(region=hierid).values, delta)
    # the empty bin of 2020, and the cell nobody lives in
    assert np.isnan(out.delta.sel(year=2020).isel(batch=1, slr=1)).all()
    nobody = out.delta.sel(region="CCC.3", year=2021, model=MODELS[1], ssp=SSPS[1])
    # the bin for two regions, models and SSPs, and the cell for its four bins and batches
    assert np.isnan(nobody).all() and int(np.isnan(out.delta).sum()) == 8 + 4
    assert np.isfinite(out.histclim.sel(region="AAA.1", year=2021)).all()


def test_the_quantities_go_by_bin_as_the_damages(peopled, engine, monkeypatch):
    monkeypatch.setattr(physical, "Exposure", Shown)
    wanted = ["storm_deaths", "land_lost", "height"]
    overrides = ["trajectories.chunk=9", "output.years=[2020, 2021]", f"output.physical={wanted}"]
    paths = peopled(overrides=overrides)
    scenario = paths.config.scenarios[0]
    to_finals(paths)
    runner = finish(step(paths, "percapita"))
    assert runner.step.writes["physical"] == paths.outputs / f"{scenario.id}_physical_bins.zarr"
    out = xr.open_zarr(paths.found_by_bin(scenario), chunks=None)
    names = ("storm_deaths", "land_lost", "protected_coast", "retreated_coast", "dike_height")
    assert set(out.data_vars) == {
        f"{n}_{part}" for n in (*names, "storm_deaths_per_100k") for part in ("histclim", "delta")
    }
    assert out.land_lost_delta.dims == ("region", "year", "batch", "slr", "model", "ssp")
    assert out.storm_deaths_per_100k_delta.attrs == {"units": "people per 100,000 per year"}
    assert out.land_lost_histclim.attrs == {"units": "km2"} and out.attrs["dollar_year"] == 2019
    by_region = xr.open_zarr(paths.found(scenario), chunks=None)
    binmap = xr.open_zarr(paths.binmap, chunks=None)
    population = xr.open_zarr(paths.input("population"), chunks=None)["pop"]
    position = {name: i for i, name in enumerate(by_region.scen_mc.values)}
    for region, hierid in (("IR_1", "AAA.1"), ("IR_3", "CCC.3")):
        people = population.sel(region=hierid, year=[2020, 2021]).transpose("year", "model", "ssp")
        for name in names:
            values = by_region[name].sel(impact_region=region, year=[2020, 2021])
            values = values.transpose("year", "scen_mc", "iam", "ssp").values
            histclim, delta = (np.full((2, 2, 2, 2, len(SSPS)), np.nan) for _ in range(2))
            for y, b, g in np.ndindex(2, 2, 2):
                bin_ = binmap.isel(year=y, batch=b, slr=g)
                if not str(bin_.scenario.values):
                    continue
                sample = int(bin_["sample"])
                changed = position[f"{bin_.scenario.values}_{sample}"]
                histclim[y, b, g] = values[y, position[f"ncc_ar6_{sample}"]]
                delta[y, b, g] = values[y, changed] - histclim[y, b, g]
            mine = out.sel(region=hierid)
            np.testing.assert_array_equal(mine[f"{name}_histclim"].values, histclim)
            np.testing.assert_array_equal(mine[f"{name}_delta"].values, delta)
            if name == "storm_deaths":
                with np.errstate(divide="ignore", invalid="ignore"):
                    rate = np.where(
                        people.values[:, None, None] > 0, 1e5 / people.values[:, None, None], np.nan
                    )
                np.testing.assert_allclose(
                    mine.storm_deaths_per_100k_delta.values, delta * rate, rtol=1e-6
                )
                np.testing.assert_allclose(
                    mine.storm_deaths_per_100k_histclim.values, histclim * rate, rtol=1e-6
                )
    # nobody lives in CCC.3 under SSP3 of the second model in 2021: no rate, but the deaths
    nobody = out.sel(region="CCC.3", year=2021, model=MODELS[1], ssp=SSPS[1])
    assert np.isnan(nobody.storm_deaths_per_100k_delta).all()
    assert np.isfinite(nobody.storm_deaths_delta).all()


def test_the_scenarios_of_a_run_join_along_adapt_type(peopled, engine):
    paths = peopled(
        ["optimal", "fixedadapt"], overrides=["trajectories.chunk=9", "output.years=[2020, 2021]"]
    )
    to_finals(paths)
    for s in [s for s in paths.plan() if s.kind == "percapita"]:
        finish(stages.load(paths.config, paths, s))
    combine = paths.step("combine")
    assert set(combine.reads) == {s.id for s in paths.config.scenarios}
    runner = stages.load(paths.config, paths, combine)
    assert not runner.done()
    runner.run()
    both = xr.open_zarr(paths.combined, chunks=None)
    assert both.delta.dims == ("adapt_type", "region", "year", "batch", "slr", "model", "ssp")
    # under the names the project gives its scenarios
    assert list(both.adapt_type.values) == ["fixedadapt", "optimal"]
    assert both.delta.encoding["chunks"][0] == 1
    for scenario, label in zip(paths.config.scenarios, ["optimal", "fixedadapt"], strict=True):
        one = xr.open_zarr(paths.percapita(scenario), chunks=None)
        for name in ("histclim", "delta"):
            np.testing.assert_array_equal(both[name].sel(adapt_type=label).values, one[name].values)
    assert (both.delta.sel(adapt_type="optimal") != both.delta.sel(adapt_type="fixedadapt")).any()


def test_the_gmsl_of_each_bin_goes_beside_the_per_capita_results(peopled):
    paths = peopled(subset=early())
    step = paths.step("gmsl")
    assert dict(step.reads) == {"binmap": paths.binmap, "percapita": paths.combined}
    assert step.writes["gmsl"] == paths.outputs / "gmsl.zarr"
    # the years and batch names of the results, which hold one of the bin map's years
    results = xr.Dataset(coords={"year": [2020], "batch": ["batch0", "batch1"], "slr": [0, 1]})
    results.to_zarr(paths.combined, zarr_format=2)
    runner = stages.load(paths.config, paths, step)
    assert not runner.done()
    runner.run()
    out = xr.open_zarr(paths.gmsl, chunks=None)
    assert list(out.data_vars) == ["gmsl"] and out.gmsl.dims == ("year", "batch", "slr")
    assert out.gmsl.dtype == "int16" and out.gmsl.attrs == {"units": "mm"}
    assert list(out.year.values) == [2020] and list(out.batch.values) == ["batch0", "batch1"]
    np.testing.assert_array_equal(out.gmsl.values, np.arange(40, 44).reshape(1, 2, 2))
    assert runner.done()


def test_a_subset_of_years_has_per_capita_damages_for_them(peopled, engine):
    paths = peopled(
        subset=early(2021), overrides=["trajectories.chunk=9", "output.years=[2020, 2021]"]
    )
    # two segments that cover no region between them: the finals come from a whole run
    whole = peopled(overrides=["trajectories.chunk=9", "output.years=[2020, 2021]"])
    to_finals(whole)
    runner = step(paths, "percapita")
    assert list(runner.years) == [2021]


def test_a_subset_of_batches_has_the_results_of_those_batches(peopled, engine):
    overrides = ["trajectories.chunk=9", "output.years=[2020, 2021]", 'trajectories.keep="bins"']
    paths = peopled(overrides=overrides)
    scenario = paths.config.scenarios[0]
    stores = (paths.adapted(scenario), paths.final(scenario), paths.percapita(scenario))
    to_finals(paths)
    finish(step(paths, "percapita"))
    whole = xr.open_zarr(stores[2], chunks=None).load()
    for path in stores:
        shutil.rmtree(path)

    text = '[subset]\nname = "second"\nbatches = [1]\n'
    (cfg.CONFIG_DIR / "subsets" / "second.toml").write_text(text)
    paths = peopled(subset="second", overrides=overrides)
    assert paths.config.subset.batches == (1,)
    for kind in ("adapt", "aggregate", "percapita"):
        finish(step(paths, kind))
    costs = xr.open_zarr(stores[0], chunks=None)
    assert list(costs.scen_mc.values) == [
        "ncc_ar6_5", "ncc_ar6_7", "ssp2_wf_1_5", "ssp2_wf_1_7", "ssp5_wf_2_7",
    ]  # fmt: skip
    # of 2020 the batch reads one pair and its sample, of 2021 two others and theirs
    read = costs.costs.isel(seg_ir=0, case=0, ssp=0, iam=0).notnull().values
    np.testing.assert_array_equal(
        read, [[False, True, False, True, False], [True, True, True, False, True]]
    )
    out = xr.open_zarr(stores[2], chunks=None).load()
    assert list(out.batch.values) == ["batch1"]
    for name in ("histclim", "delta"):
        np.testing.assert_array_equal(out[name].values, whole[name].sel(batch=["batch1"]).values)
    step(paths, "combine").run()
    step(paths, "gmsl").run()
    levels = xr.open_zarr(paths.gmsl, chunks=None).gmsl
    assert list(levels.batch.values) == ["batch1"]
    binmap = xr.open_zarr(paths.binmap, chunks=None)
    np.testing.assert_array_equal(levels.values, binmap.gsl_msl05.sel(batch=[1]).values)


def test_a_run_keeps_of_each_trajectory_the_years_the_bins_read(peopled, engine):
    overrides = ["trajectories.chunk=4", "output.years=[2010, 2020, 2021]"]
    paths = peopled(overrides=overrides)
    scenario = paths.config.scenarios[0]
    stores = (paths.adapted(scenario), paths.final(scenario), paths.percapita(scenario))
    to_finals(paths)
    finish(step(paths, "percapita"))
    costs, final, percapita = (xr.open_zarr(path, chunks=None).load() for path in stores)
    for path in stores:
        shutil.rmtree(path)

    kept = [*overrides, 'trajectories.keep="bins"', 'trajectories.whole=["IR_2"]']
    paths = peopled(overrides=kept)
    assert paths.config.hash != cfg.resolve("test", "regional-scc", overrides=OVERRIDES).hash
    for kind in ("adapt", "aggregate", "percapita"):
        finish(step(paths, kind))
    # 2010 is no year of the bin map; 2020 reads two pairs and their samples; 2021 all but one
    read = np.zeros((3, len(TRAJECTORIES)), dtype=bool)
    read[1, [0, 2, 6, 7]] = True
    read[2, [0, 1, 2, 3, 4, 5, 7, 8]] = True
    out = xr.open_zarr(stores[0], chunks=None)
    array = json.loads((stores[0] / "costs" / ".zarray").read_text())
    assert array["compressor"]["id"] == zarrio.SPARSE.codec_id == "zstd"
    np.testing.assert_array_equal(out.optimal_case.values, costs.optimal_case.values)
    for i, region in enumerate(SEG_IRS):
        whole = region.endswith("IR_2")
        mine = costs.costs.isel(seg_ir=i).values
        expected = mine if whole else np.where(read[None, :, :, None, None], mine, np.nan)
        np.testing.assert_array_equal(out.costs.isel(seg_ir=i).values, expected)
    out = xr.open_zarr(stores[1], chunks=None)
    for region in ("IR_1", "IR_2", "IR_3"):
        mine = final.costs.sel(impact_region=region).values
        expected = (
            mine if region == "IR_2" else np.where(read[None, :, :, None, None], mine, np.nan)
        )
        np.testing.assert_array_equal(out.costs.sel(impact_region=region).values, expected)
    out = xr.open_zarr(stores[2], chunks=None)
    for name in ("histclim", "delta"):
        np.testing.assert_array_equal(out[name].values, percapita[name].values)


def test_a_year_the_bins_read_must_be_in_the_final(peopled, engine, capsys):
    paths = peopled(
        overrides=["trajectories.chunk=9", "output.years=[2020, 2021]", 'trajectories.keep="bins"']
    )
    to_finals(paths)
    final = paths.final(paths.config.scenarios[0])
    costs = xr.open_zarr(final, chunks=None).costs.load()
    # ssp5_wf_2_3 in 2020, which a bin reads
    costs.loc[{"impact_region": "IR_3", "year": 2020, "scen_mc": "ssp5_wf_2_3"}] = np.nan
    costs.to_dataset().to_zarr(final, mode="r+", zarr_format=2)
    runner = step(paths, "percapita")
    runner.prepare()
    with pytest.raises(stages.StepError):
        stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert "null costs in the final of IR_3" in capsys.readouterr().err


def test_what_a_run_keeps_is_all_or_the_bins(staged, engine):
    with pytest.raises(ConfigError, match="'some' is not one of all, bins"):
        staged(overrides=['trajectories.keep="some"'])
    with pytest.raises(ConfigError, match='kept whole when keep = "bins"'):
        staged(overrides=['trajectories.whole=["IR_2"]'])
    paths = staged(overrides=['trajectories.keep="bins"', 'trajectories.whole=["IR_9"]'])
    finish(step(paths, "refa"))
    step(paths, "sliiders").run()
    with pytest.raises(ConfigError, match="IR_9 not in the run"):
        _ = step(paths, "adapt").whole


def test_a_region_without_a_name_is_refused(peopled, engine):
    paths = peopled(overrides=["trajectories.chunk=9", "output.years=[2020, 2021]"])
    to_finals(paths)
    names = pd.DataFrame({"hierid": ["AAA.1"]}, index=pd.Index([1], name="gadmid"))
    names.to_parquet(paths.input("region_names"))
    with pytest.raises(stages.StepError, match="has no region 2"):
        step(paths, "percapita").templates()


def test_the_model_waits_for_a_whole_sea_level_store(staged, engine, capsys):
    paths = staged()
    xr.Dataset({"lsl_msl05": ("site_id", [1])}).to_zarr(paths.slr("local"), zarr_format=2, mode="w")
    runner = step(paths, "refa")
    runner.prepare()
    with pytest.raises(stages.StepError):
        stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert "has no lsl_ncc_msl05" in capsys.readouterr().err


def test_a_chain_runs_every_step_of_a_project_with_trajectories(peopled, engine, capsys):
    from test_slurm import first_wave, run_wave

    scenarios = ["optimal", "fixedadapt"]
    overrides = [
        "trajectories.chunk=4",
        "output.years=[2020, 2021]",
        'socioeconomics.source="store"',
    ]
    paths = peopled(scenarios, overrides=overrides)
    argv = ["jobs", "--site", "test", "--project", "regional-scc", "--scenarios", *scenarios]
    for override in [*OVERRIDES, *overrides]:
        argv += ["--set", override]
    # the sea level and the segment store are the stand-ins of the fixture
    assert cli.main([*argv, "--run-id", "r1", "--existing", f"slr={paths.slr('local')}"]) == 0
    out = capsys.readouterr().out
    # four segments by three chunks of trajectories; a shard is a segment or two
    submit = first_wave(paths)
    waves = []
    while submit:
        waves.append({p.name.removesuffix(".sbatch") for p in submit.parent.glob("*.sbatch")})
        code, submit = run_wave(submit)
        assert code == 0
    local, own = "income-local.climate-local", "income-own_2000_2014.climate-local.method-rescale"
    assert waves == [
        {"gate", "sliiders_income-local"},
        {"gate", "refa_income-local", "refa_income-local.stores"},
        {"gate", f"adapt_{local}", f"adapt_{local}.stores"},
        {"gate", *(f"aggregate_{s}{end}" for s in (local, own) for end in ("", ".stores"))},
        {"gate", *(f"percapita_{s}{end}" for s in (local, own) for end in ("", ".stores"))},
        {"gate", "combine"},
        {"gate", "gmsl"},
    ], out
    assert capsys.readouterr().out.endswith("every step is finished\n")
    both = xr.open_zarr(paths.combined, chunks=None)
    assert list(both.adapt_type.values) == ["fixedadapt", "optimal"]
    assert xr.open_zarr(paths.gmsl, chunks=None).gmsl.shape == (2, 2, 2)
    # an adapt element asks for the time of its segments: the longest holds the segment
    # of two regions, 2 * 4 / 1000 a task, three tasks
    wave = first_wave(paths).parent.parent / "wave-03"
    text = (wave / f"adapt_{local}.sbatch").read_text()
    assert f"#SBATCH --time={slurm.limit(600 + 2 * 1 * 7)}\n" in text
    # and for the memory of the segment of two regions, in every element
    assert f"#SBATCH --mem={1024 + 2 * 500}M\n" in text
    # three shards, two at once on the node's two cores
    assert "#SBATCH --array=0-2%2\n" in text
