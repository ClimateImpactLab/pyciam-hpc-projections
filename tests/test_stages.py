import functools

import numpy as np
import pytest
import xarray as xr
from conftest import (
    OVERRIDES,
    REGIONS,
    SAMPLES,
    SCENARIOS,
    SEG_IRS,
    SEGS,
    needs_project,
    npv_value,
    pool_runner,
    refa_value,
    write_v3,
)

from pyciam_hpc import config as cfg
from pyciam_hpc import deflator, stages
from pyciam_hpc.config import ConfigError
from pyciam_hpc.paths import Step
from pyciam_hpc.probe import probe
from pyciam_hpc.stages import inputs
from pyciam_hpc.stages.aggregate import by_group


def step(paths, kind):
    """The runner of the run's one step of a kind."""
    (name,) = [s.name for s in paths.plan() if s.kind == kind and not s.existing]
    return stages.load(paths.config, paths, paths.step(name))


def run_all(paths, upto="aggregate"):
    for kind in ("sliiders", "sliiders-seg", "refa", "calc", "optimize", "aggregate"):
        for s in [s for s in paths.plan() if s.kind == kind and not s.existing]:
            runner = stages.load(paths.config, paths, s)
            if isinstance(runner, stages.StoreStep):
                runner.run()
            else:
                runner.prepare()
                stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
                assert not runner.unfinished()
        if kind == upto:
            return


def test_local_income_store_keeps_values_and_renames_exposure(run):
    paths = run()
    runner = step(paths, "sliiders")
    runner.run()
    source = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    ir = xr.open_zarr(paths.ir_store(paths.config.scenarios[0]), chunks=None)
    assert {"K_2019", "pop_2019"} <= set(ir.data_vars) and "K_2014" not in ir.data_vars
    xr.testing.assert_identical(ir.rho, source.rho)
    xr.testing.assert_identical(ir.vsl, source.vsl)
    assert ir.seg_ir.dtype.kind == "U" and (paths.input("sliiders_ir") / "zarr.json").is_file()
    assert (runner.store / ".zgroup").is_file() and not list(runner.store.rglob("zarr.json"))
    np.testing.assert_array_equal(ir.pop_2019.values, source.pop_2014.values)


def test_the_regional_engine_reads_the_exposure_under_its_own_names(regional):
    paths = regional()
    runner = step(paths, "sliiders")
    runner.run()
    source = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    ir = xr.open_zarr(runner.store, chunks=None)
    assert {"K_2014", "pop_2014"} <= set(ir.data_vars) and "K_2019" not in ir.data_vars
    np.testing.assert_array_equal(ir.pop_2014.values, source.pop_2014.values)
    xr.testing.assert_identical(ir.rho, source.rho)


@needs_project("regional-scc")
def test_regional_scc_collapses_the_store_it_is_given(regional):
    paths = regional()
    step(paths, "sliiders").run()
    runner = step(paths, "sliiders-seg")
    runner.run()
    seg = xr.open_zarr(runner.store, chunks=None)
    source = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    assert list(seg.seg.values) == sorted(set(SEGS))
    both = source.pop_2014.isel(seg_ir=[1, 2]).sum("seg_ir")
    np.testing.assert_allclose(seg.pop_2014.sel(seg="seg_00002"), both)
    # this engine weighs the store's vsl into the segments, which refA then reads
    assert "vsl" in seg.data_vars


def test_national_weights_are_the_2010_population_of_each_country(regional, tmp_path):
    national = "income-global.climate-local.weights-national_pop_ssp2_iiasa_2010"
    paths = regional([national])
    regions = ["USA.1.2", "USA.3", "MEX.1", "CAN.2.1", "FRA.1", "SMX.1", "ZZZ.9"]
    people = np.array([10.0, 30.0, 25.0, 5.0, 60.0, 7.0, 1000.0], dtype="float32")
    values = np.zeros((2, len(regions), 2, 2), dtype="float32")
    # other SSPs, models and years hold numbers that must not be read
    values[:] = 1e6
    values[0, :, 0, 0] = people
    population = xr.Dataset(
        {"pop": (("ssp", "region", "model", "year"), values)},
        coords={
            "ssp": ["SSP2", "SSP3"],
            "region": np.array(regions, dtype=object),
            "model": np.array(["IIASA GDP", "OECD Env-Growth"], dtype=object),
            "year": [2010, 2015],
        },
    )
    population.to_zarr(paths.input("national_population"), zarr_format=2)
    (runner,) = [
        stages.load(paths.config, paths, s)
        for s in paths.plan()
        if s.kind == "sliiders" and "national" in s.name
    ]
    assert runner.step.reads["national_population"] == paths.input("national_population")
    runner.run()
    source = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    ir = xr.open_zarr(runner.store, chunks=None)
    weights = {"USA": 40.0, "MEX": 25.0, "CAN": 5.0, "FRA": 60.0}
    mean = source.rho.sel(year=slice(2000, 2014)).mean("year")
    expected = sum(mean.sel(country=c) * w for c, w in weights.items()) / sum(weights.values())
    for country in source.country.values:
        np.testing.assert_allclose(ir.rho.sel(country=country, year=2030), expected)
    assert "pop_2014" in ir.data_vars

    # a country of the store without population is refused, not left without weight
    population.sel(region=[r for r in regions if not r.startswith("FRA")]).to_zarr(
        paths.input("national_population"), zarr_format=2, mode="w"
    )
    with pytest.raises(ConfigError, match="has no population for FRA"):
        runner.dataset()


def test_national_weights_are_added_one_after_another(tmp_path):
    # in float32 a one added to 2**24 is lost and sixteen ones added before it are not, so
    # each sum below has this value in the order of the store and another in any other
    big, ones = 2.0**24, [1.0] * 16
    small = [f"C{k:02d}" for k in range(16)]
    regions = [x for pair in zip([big, *ones], [*ones, big], strict=True) for x in pair]
    names = [f"{'AAA' if k % 2 == 0 else 'BBB'}.{k}" for k in range(len(regions))]
    population = xr.Dataset(
        {"pop": (("ssp", "region", "model", "year"), np.zeros((1, 34 + 16, 1, 1), "float32"))},
        coords={
            "ssp": ["SSP2"],
            "region": np.array(names + [f"{c}.1" for c in small], dtype=object),
            "model": np.array(["IIASA GDP"], dtype=object),
            "year": [2010],
        },
    )
    population.pop[0, :, 0, 0] = regions + [1.0] * 16
    population.to_zarr(tmp_path / "population.zarr", zarr_format=2)
    countries = ["BBB", "AAA", *small]
    weights = inputs.national_population(tmp_path / "population.zarr", countries)
    assert weights.dtype == "float32"
    assert list(weights.values[:2]) == [big + 16, big]

    # BBB holds no rho under the second SSP, so its weight is not in that total
    rho = np.empty((len(countries), 15, 2))
    rho[0], rho[1], rho[2:] = 0.25, 0.5, 0.125
    rho[0, :, 1] = np.nan
    coords = {"country": np.array(countries, dtype=object), "year": range(2000, 2015)}
    ds = xr.Dataset({"rho": (("country", "year", "ssp"), rho)}, coords=coords)
    mean = inputs.global_rho(ds, "national_pop_ssp2_iiasa_2010", tmp_path / "population.zarr")
    both = 0.25 * (big + 16) + 0.5 * big + 0.125 * 16
    one = 0.5 * big + 0.125 * 16
    np.testing.assert_array_equal(mean.values, [both / (2 * big + 16), one / big])


def test_global_income_store_has_one_rho(run):
    paths = run(["glocal"])
    for s in [s for s in paths.plan() if s.kind == "sliiders"]:
        stages.load(paths.config, paths, s).run()
    source = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    ir = xr.open_zarr(paths.ir_store(paths.config.scenarios[0]), chunks=None)
    # FRA has no segment, so no weight
    weights = {"USA": 0.0, "MEX": 0.0, "CAN": 0.0}
    populations = source.pop_2014.sum("elev").values
    for country, pop in zip(source.seg_country.values, populations, strict=True):
        weights[country] += pop
    mean = source.rho.sel(year=slice(2000, 2014)).mean("year")
    expected = sum(mean.sel(country=c) * w for c, w in weights.items()) / sum(weights.values())
    for country in source.country.values:
        for year in (2000, 2030):
            np.testing.assert_allclose(ir.rho.sel(country=country, year=year), expected, rtol=1e-12)
    xr.testing.assert_identical(ir.ypcc, source.ypcc)
    # the shared refA still collapses from local income
    assert (
        paths.ir_store(paths.config.scenarios[0])
        != paths.step("sliiders-seg:income-local").reads["ir"]
    )


def test_a_store_step_leaves_nothing_half_written(run, monkeypatch):
    paths = run()
    runner = step(paths, "sliiders")
    monkeypatch.setattr(xr.Dataset, "to_zarr", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        runner.run()
    assert not runner.done() and not runner.store.exists()
    monkeypatch.undo()
    runner.run()
    assert runner.done()
    with pytest.raises(FileExistsError):
        runner.run()
    runner.run(overwrite=True)


def test_vsl_from_the_store_needs_one(run):
    paths = run()
    source = paths.input("sliiders_ir")
    ds = xr.open_zarr(source, chunks=None).load().drop_vars("vsl")
    write_v3(ds, source, mode="w")
    with pytest.raises(ConfigError, match="has no vsl"):
        step(paths, "sliiders").run()


def test_seg_store_collapses_regions_to_segments(run):
    paths = run()
    run_all(paths, upto="sliiders-seg")
    source = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    seg = xr.open_zarr(paths.seg_store(paths.config.scenarios[0]), chunks=None)
    assert list(seg.seg.values) == sorted(set(SEGS))
    both = source.pop_2014.isel(seg_ir=[1, 2]).sum("seg_ir")
    np.testing.assert_allclose(seg.pop_2019.sel(seg="seg_00002"), both)
    assert "ref_income" in seg.data_vars


def test_refa_is_written_in_whole_chunks_by_pyciam(run, model):
    paths = run()
    run_all(paths, upto="sliiders-seg")
    runner = step(paths, "refa")
    runner.prepare()
    assert len(runner.unfinished()) == len(runner.grid()) == 2 * 2
    first = runner.grid().tasks()[0]
    stages.run_tasks(runner, [first], log=lambda line: None)
    assert [t.index for t in runner.unfinished()] == [(0, 1), (1, 0), (1, 1)]
    assert runner.shard(0, 2) == [runner.grid().task((0, 1))]
    stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    refa = xr.open_zarr(runner.store, chunks=None).refA
    assert refa.dims == ("sample", "seg") and refa.dtype == "float64"
    assert float(refa.sel(seg="seg_00003", sample=4)) == refa_value("seg_00003", 4)
    assert probe(runner.store, "refA").complete


@pytest.mark.parametrize(
    "chunks",
    [
        ["chunks.refa_seg=1", "chunks.seg=1"],
        ["chunks.sample=1", "chunks.optimize_sample=1"],
        ["chunks.refa_seg=1", "chunks.seg=1", "chunks.sample=1", "chunks.optimize_sample=1"],
    ],
)
def test_tasks_of_one_segment_or_one_sample_keep_their_dimensions(run, model, chunks):
    paths = run(overrides=chunks)
    run_all(paths)
    scenario = paths.config.scenarios[0]
    refa = xr.open_zarr(paths.refa(scenario), chunks=None).refA
    # pyCIAM's get_refA does not run one segment or one sample alone
    assert refa.shape == (len(SAMPLES), len(set(SEGS))) and refa.dims == ("sample", "seg")
    for seg in refa.seg.values:
        for sample in SAMPLES:
            assert float(refa.sel(seg=seg, sample=sample)) == refa_value(seg, sample)
    ds = xr.open_zarr(paths.costs_by_case(scenario), chunks=None)
    cell = {"seg_ir": SEG_IRS[3], "scenario": "tlim3.0", "sample": 5, "ssp": "SSP3", "iam": "OECD"}
    assert float(ds.npv.isel(case=4).sel(cell)) == npv_value(
        4, SEG_IRS[3], "tlim3.0", 5, *("SSP3", "OECD")
    )
    for name in ("costs", "npv", "optimal_case"):
        assert probe(paths.costs_by_case(scenario), name).complete
    assert ds.npv.notnull().all() and ds.costs.notnull().all()
    final = xr.open_zarr(paths.final(scenario), chunks=None).costs
    assert final.notnull().all() and probe(paths.final(scenario), "costs").complete


def test_a_lone_segment_runs_with_another_of_the_store():
    assert list(stages.with_another(["b"], ["a", "b", "c"], "segment")) == ["b", "a"]
    assert list(stages.with_another(np.array([3]), np.arange(1, 7), "sample")) == [3, 1]
    pair = np.array(["a", "b"])
    assert stages.with_another(pair, ["a", "b", "c"], "segment") is pair
    with pytest.raises(stages.StepError, match="does not run one segment alone"):
        stages.with_another(["a"], ["a"], "segment")


def pool(name, **kwargs):
    """What builds the runner of a step in each process of a pool."""
    layers = ("test", "inequality", None, OVERRIDES, ["fulladapt"], [])
    return functools.partial(pool_runner, layers, "r1", name, cfg.CONFIG_DIR, **kwargs)


def test_tasks_run_at_once_in_processes_of_their_own(run, model):
    paths = run()
    run_all(paths, upto="sliiders-seg")
    runner = step(paths, "refa")
    runner.prepare()
    lines, report = [], {}
    make = pool("refa:income-local")
    stages.run_tasks(runner, runner.unfinished(), lines.append, workers=3, make=make, report=report)
    assert not runner.unfinished() and probe(runner.store, "refA").complete
    refa = xr.open_zarr(runner.store, chunks=None).refA
    assert float(refa.sel(seg="seg_00003", sample=4)) == refa_value("seg_00003", 4)
    assert len(lines) == 4 and all(" done in " in line and " MB | " in line for line in lines)
    assert report["workers"] == 3 and report["peak_rss_mb"] > 0
    assert sorted(report["tasks"]["done"]) == [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert report["tasks"]["failed"] == []
    assert report["task_seconds"]["max"] >= report["task_seconds"]["median"] >= 0
    with pytest.raises(ValueError, match="need make"):
        stages.run_tasks(runner, runner.grid().tasks(), workers=2)


def test_a_task_that_fails_in_a_process_leaves_the_others_to_finish(run, model, capsys):
    paths = run()
    run_all(paths, upto="sliiders-seg")
    runner = step(paths, "refa")
    runner.prepare()
    report = {}
    make = pool("refa:income-local", fail=(1, 0))
    with pytest.raises(stages.StepError, match="1 of 4 tasks failed"):
        stages.run_tasks(runner, runner.unfinished(), lambda _: None, 2, make, report)
    assert [t.index for t in runner.unfinished()] == [(1, 0)]
    assert report["tasks"]["failed"] == [[1, 0]] and len(report["tasks"]["done"]) == 3
    assert "RuntimeError: no luck" in capsys.readouterr().err


def test_a_process_that_dies_fails_the_tasks_still_to_run(run, model):
    paths = run()
    run_all(paths, upto="sliiders-seg")
    runner = step(paths, "refa")
    runner.prepare()
    lines, report = [], {}
    make = pool("refa:income-local", die=(0, 0))
    with pytest.raises(stages.StepError, match="of 4 tasks failed"):
        stages.run_tasks(runner, runner.unfinished(), lines.append, 2, make, report)
    assert any("failed: BrokenProcessPool" in line for line in lines)
    assert [0, 0] in report["tasks"]["failed"]
    # what is left runs again, as a later job would run it
    left = runner.unfinished()
    assert runner.grid().task((0, 0)) in left
    stages.run_tasks(runner, left, lambda _: None, 2, pool("refa:income-local"))
    assert not runner.unfinished()


def test_calc_keeps_the_output_years_of_the_solve_cases(run, model):
    paths = run()
    run_all(paths, upto="calc")
    runner = step(paths, "optimize")
    ds = xr.open_zarr(runner.store, chunks=None)
    assert ds.costs.dims == (
        "case", "costtype", "seg_ir", "scenario", "sample", "year", "ssp", "iam"
    )  # fmt: skip
    assert ds.costs.encoding["chunks"] == (10, 6, 2, 3, 3, 2, 2, 2)
    assert ds.costs.dtype == "float32" and ds.npv.dtype == "float64"
    assert list(ds.year.values) == [2010, 2020]
    assert list(ds.scenario.values) == ["ncc_ar6", *SCENARIOS]
    cell = {"seg_ir": SEG_IRS[3], "scenario": "tlim3.0", "sample": 5, "ssp": "SSP3"}
    cell["iam"] = "OECD"
    npv = npv_value(4, SEG_IRS[3], "tlim3.0", 5, "SSP3", "OECD")
    assert float(ds.npv.isel(case=4).sel(cell)) == npv
    expected = np.float32(npv * 2 / 21 * 1.15)
    assert float(ds.costs.isel(case=4, costtype=1).sel({**cell, "year": 2020})) == expected
    assert ds.costs.sel(case="optimalfixed").isnull().all()
    assert len(probe(runner.store, "costs").missing) == 3 * 2


def test_calc_refuses_regions_without_refa(run, model):
    paths = run()
    run_all(paths, upto="sliiders-seg")
    step(paths, "refa").prepare()
    runner = step(paths, "calc")
    runner.prepare()
    with pytest.raises(stages.StepError, match="1 of 1 tasks failed"):
        stages.run_tasks(runner, runner.grid().tasks()[:1], log=lambda line: None)
    assert len(runner.unfinished()) == len(runner.grid())


def test_optimize_picks_one_case_per_segment(run, model):
    from pyCIAM.constants import SOLVCASES

    paths = run()
    run_all(paths, upto="optimize")
    ds = xr.open_zarr(step(paths, "aggregate").step.reads["costs"], chunks=None).load()
    assert ds.costs.notnull().all() and ds.npv.notnull().all()
    solve = ds.npv.sel(case=SOLVCASES)
    for segment in sorted(set(SEGS)):
        regions = [r for r, s in zip(SEG_IRS, SEGS, strict=True) if s == segment]
        total = solve.sel(seg_ir=regions).sum("seg_ir")
        best = total.where(total.case != "noAdaptation", total - 1).argmin("case")
        for region in regions:
            chosen = ds.optimal_case.sel(seg_ir=region)
            np.testing.assert_array_equal(chosen, best.transpose(*chosen.dims))
            picked = ds.costs.sel(case=SOLVCASES, seg_ir=region).isel(case=best)
            np.testing.assert_array_equal(
                ds.costs.sel(case="optimalfixed", seg_ir=region),
                picked.transpose(*ds.costs.sel(case="optimalfixed", seg_ir=region).dims),
            )
    assert len(np.unique(ds.optimal_case)) > 3


def test_optimize_refuses_a_segment_stage_4_has_not_finished(run, model):
    paths = run()
    run_all(paths, upto="refa")
    calc = step(paths, "calc")
    calc.prepare()
    # only the second chunk is written, which holds one of the two regions of seg_00002
    stages.run_tasks(calc, calc.grid().shard(1, 3), log=lambda line: None)
    runner = step(paths, "optimize")
    with pytest.raises(stages.StepError, match="1 of 1 tasks failed"):
        stages.run_tasks(runner, runner.grid().shard(1, 3), log=lambda line: None)
    assert len(runner.unfinished()) == len(runner.grid())


def test_aggregate_sums_regions_and_writes_the_views(run, model):
    paths = run()
    run_all(paths)
    scenario = paths.config.scenarios[0]
    costs = xr.open_zarr(paths.costs_by_case(scenario), chunks=None).costs
    final = xr.open_zarr(paths.final(scenario), chunks=None)
    assert list(final.impact_region.values) == ["IR_1", "IR_2", "IR_3"]
    assert list(final.case.values) == ["noAdaptation", "optimalfixed"]
    assert list(final.iam.values) == ["IIASA GDP", "OECD Env-Growth"]
    assert final.costs.dtype == "float32" and final.attrs == {"dollar_year": 2019}
    for region in ("IR_1", "IR_3"):
        members = [r for r, ir in zip(SEG_IRS, REGIONS, strict=True) if ir == region]
        expected = costs.sel(case=["noAdaptation", "optimalfixed"], seg_ir=members).sum("seg_ir")
        np.testing.assert_allclose(
            final.costs.sel(impact_region=region).values, expected.values, rtol=1e-6
        )
    gadmid = xr.open_zarr(paths.final(scenario, "gadmid"), chunks=None)
    coastal = xr.open_zarr(paths.final(scenario, "gadmid_coastal"), chunks=None)
    assert list(gadmid.gadmid.values) == [1, 2, 3] and list(coastal.gadmid.values) == [1, 3]
    np.testing.assert_array_equal(gadmid.costs.values, final.costs.values)
    np.testing.assert_array_equal(coastal.costs.values, gadmid.costs.sel(gadmid=[1, 3]).values)


def test_sums_add_in_the_order_of_the_chunks_of_the_whole_dimension():
    big = 2.0**24  # in float32, big + 1 is big and big + 2 is not
    names = [f"s{i}" for i in range(18)]
    groups = xr.DataArray([*"aaabbb", *"cd" * 6], dims="x", coords={"x": names}, name="g")
    values = [big, 1, 1, big, 1, 1, big, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    block = xr.DataArray(
        np.array([values, values], "float32"), dims=("k", "x"), coords={"x": names}
    )
    total = by_group(block, groups, 2)
    assert total.dtype == "float32" and total.dims == ("k", "g")
    # a: (big + 1) + 1; b: big + (1 + 1); c: the first four chunks, big, then the next four, 1 + 1
    np.testing.assert_array_equal(
        total.sel(g=["a", "b", "c", "d"]).values[0], [big, big + 2, big + 2, 0]
    )
    part = by_group(block.isel(x=slice(3, 6)), groups, 2)
    np.testing.assert_array_equal(part.values, [[big + 2], [big + 2]])
    assert list(part.g.values) == ["b"]


def test_aggregate_converts_to_the_output_dollar_year(run, model):
    run_all(run())
    paths = run(overrides=["dollars.output_year=2025"])
    assert paths.run.name == "r1"
    scenario = paths.config.scenarios[0]
    plain = xr.open_zarr(paths.final(scenario), chunks=None).costs.load()
    runner = step(paths, "aggregate")
    runner.prepare(overwrite=True)
    stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    final = xr.open_zarr(paths.final(scenario), chunks=None)
    factor = deflator.factor(2019, 2025)
    assert final.attrs["dollar_year"] == 2025 and final.attrs["deflator_factor"] == factor
    np.testing.assert_allclose(final.costs.values, plain.values * factor, rtol=1e-6)


def test_aggregate_refuses_null_costs(run, model):
    paths = run()
    run_all(paths, upto="calc")
    runner = step(paths, "aggregate")
    runner.prepare()
    with pytest.raises(stages.StepError):
        stages.run_tasks(runner, runner.unfinished(), log=lambda line: None)
    assert len(runner.unfinished()) == len(runner.grid())


def test_a_subset_runs_whole_segments_and_the_first_samples(run, model):
    paths = run(subset="pair")
    run_all(paths)
    final = xr.open_zarr(paths.final(paths.config.scenarios[0]), chunks=None)
    assert list(final.sample.values) == list(SAMPLES[:3])
    assert list(final.impact_region.values) == ["IR_1", "IR_3"]
    refa = xr.open_zarr(paths.refa(paths.config.scenarios[0]), chunks=None)
    assert list(refa.seg.values) == ["seg_00001", "seg_00003"]
    with pytest.raises(ConfigError, match="seg_99999 not in"):
        other = run(subset="pair", overrides=['subset.segments=["seg_99999"]'])
        step(other, "refa").prepare(overwrite=True)


def test_existing_results_do_not_run(run, model):
    paths = run()
    run_all(paths, upto="refa")
    refa = paths.refa(paths.config.scenarios[0])
    other = run(existing=[f"refa:income-local={refa}"])
    assert other.step("refa:income-local").existing
    with pytest.raises(ConfigError, match="existing result and does not run"):
        stages.load(other.config, other, other.step("refa:income-local"))
    slr = Step(1, "slr", {}, {"slr": paths.stores / "slr.zarr"})
    with pytest.raises(ConfigError, match="the stages of inequality do not produce it"):
        stages.load(paths.config, paths, slr)


def test_a_step_is_refused_while_an_input_it_reads_is_not_set(run):
    paths = run()
    step = paths.step("sliiders:income-local")
    unset = Step(2, step.name, {"sliiders_ir": None}, step.writes)
    with pytest.raises(ConfigError, match=r"reads inputs\.sliiders_ir, which is not set"):
        stages.load(paths.config, paths, unset)
