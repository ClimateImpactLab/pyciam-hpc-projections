"""Stage 1 on a small store of samples laid out as the real one: sites in chunks of
three, one chunk file per scenario with every workflow in it."""

import numpy as np
import pytest
import xarray as xr
from conftest import SEGS

from pyciam_hpc import config as cfg
from pyciam_hpc import stages
from pyciam_hpc.paths import RunPaths
from pyciam_hpc.stages import slr

WORKFLOWS, SSPS = ["wf_1", "wf_2", "wf_3"], ["ssp1", "ssp2"]
# wf_2 has ssp2 from ssp1 and wf_3 has ssp1 from ssp2: those pairs are left out
SOURCE = [["ssp1", "ssp2"], ["ssp1", "ssp1"], ["ssp2", "ssp2"]]
KEPT = ["ssp1_wf_1", "ssp2_wf_1", "ssp1_wf_2", "ssp2_wf_3"]
LONS, LATS = [1.0, 1.25, 1.5, 1.75, 2.0], [1.0, 1.5, 2.0]
DECADES = [2020, 2030, 2040]


def samples(rng):
    lat, lon = (a.ravel() for a in np.meshgrid(LATS, LONS, indexing="ij"))
    shape = (len(lat), 4, len(DECADES), len(SSPS), len(WORKFLOWS))
    return xr.Dataset(
        {
            "sea_level_change": (
                ("location", "sample", "year", "scenario", "workflow"),
                # a quarter of the values are not whole, and half are negative
                (rng.integers(-1200, 1200, shape) / 4).astype("float32"),
                {"units": "mm"},
            ),
            "correlation_source": (("workflow", "scenario"), np.array(SOURCE)),
        },
        coords={
            "location": [f"{x}_{y}" for x, y in zip(lon, lat, strict=True)],
            "lon": ("location", lon),
            "lat": ("location", lat),
            "sample": np.arange(4, dtype="int16"),
            "year": np.array(DECADES, dtype="int16"),
            "scenario": SSPS,
            "workflow": WORKFLOWS,
        },
    )


@pytest.fixture
def sampled(regional, monkeypatch):
    """The regional-scc run paths, with a store of samples and tasks of two chunks of two
    sites."""
    monkeypatch.setattr(slr, "SITE_CHUNK", 2)
    monkeypatch.setattr(slr, "TASK_SITES", 4)
    make = regional
    paths = make()
    raw = samples(np.random.default_rng(1))
    chunks = {"sea_level_change": {"chunks": (3, 4, len(DECADES), 1, len(WORKFLOWS))}}
    raw.to_zarr(paths.input("slr_samples"), zarr_format=2, encoding=chunks)
    return make


def nearest(paths, segments=None):
    """The position in the store of samples of the site nearest to each seg_ir."""
    econ = xr.open_zarr(paths.input("sliiders_ir"), chunks=None)
    raw = xr.open_zarr(paths.input("slr_samples"), chunks=None)
    lon, lat = np.deg2rad(raw.lon.values), np.deg2rad(raw.lat.values)
    found = []
    for seg, x, y in zip(SEGS, econ.seg_lon.values, econ.seg_lat.values, strict=True):
        x, y = np.deg2rad(x), np.deg2rad(y)
        haversine = (
            np.sin((lat - y) / 2) ** 2 + np.cos(y) * np.cos(lat) * np.sin((lon - x) / 2) ** 2
        )
        if segments is None or seg in segments:
            found.append(int(np.argmin(haversine)))
    return np.unique(found)


def build(paths):
    step = stages.load(paths.config, paths, paths.step("slr"))
    step.prepare()
    stages.run_tasks(step, step.unfinished(), log=lambda line: None)
    return step


def test_the_plan_reads_the_store_of_samples():
    step = RunPaths(cfg.resolve("rcc", "regional-scc"), "r1").step("slr")
    assert not step.existing
    assert set(step.reads) == {"samples", "sliiders_ir"}
    assert step.reads["samples"].name == "all-workflows-all-ssps-v0.1.zarr"


def test_stage_1_keeps_the_site_nearest_to_each_segment(sampled):
    paths = sampled()
    positions = nearest(paths)
    assert 2 < len(positions) <= len(SEGS)
    step = build(paths)
    assert not step.unfinished() and len(step.grid()) == -(-len(positions) // 4)
    raw = xr.open_zarr(paths.input("slr_samples"), chunks=None)
    out = xr.open_zarr(paths.slr("local"), chunks=None)
    # in the order of the store of samples, with what pyCIAM needs to find them again
    assert list(out.site_id.values) == list(raw.location.values[positions])
    np.testing.assert_array_equal(out.lon.values, raw.lon.values[positions])
    np.testing.assert_array_equal(out.lat.values, raw.lat.values[positions])
    assert list(out.scenario.values) == KEPT
    sea = out.lsl_msl05
    assert sea.dims == ("site_id", "sample", "year", "scenario")
    assert sea.dtype == "int16" and sea.attrs["units"] == "mm"
    assert sea.encoding["chunks"][0] == 2
    assert (paths.slr("local") / ".zgroup").is_file()
    for name in KEPT:
        ssp, workflow = name.split("_", 1)
        source = raw.sea_level_change.sel(scenario=ssp, workflow=workflow).isel(location=positions)
        # towards zero: -1.75 is stored as -1
        np.testing.assert_array_equal(sea.sel(scenario=name).values, np.trunc(source.values))
    assert (raw.sea_level_change.values != np.trunc(raw.sea_level_change.values)).any()


def test_a_subset_keeps_the_sites_of_its_segments(sampled):
    paths = sampled(subset="pair")
    out = xr.open_zarr(build(paths).store, chunks=None)
    raw = xr.open_zarr(paths.input("slr_samples"), chunks=None)
    positions = nearest(paths, paths.config.subset.segments)
    assert list(out.site_id.values) == list(raw.location.values[positions])
    # every sample: the subset's count is of the samples pyCIAM runs
    assert out.sizes["sample"] == raw.sizes["sample"]


def test_a_task_names_the_chunk_files_of_its_sites(sampled):
    paths = sampled()
    step = stages.load(paths.config, paths, paths.step("slr"))
    task = step.grid().task((0,))
    blocks = sorted({int(p) // 3 for p in nearest(paths)[:4]})
    names = [f"{b}.0.0.{s}.0" for b in blocks for s in range(len(SSPS))]
    assert [f.name for f in step.chunk_files(task)] == names
    assert all(f.is_file() for f in step.chunk_files(task))


def test_a_site_whose_chunk_file_is_absent_is_refused(sampled, capsys):
    paths = sampled()
    step = stages.load(paths.config, paths, paths.step("slr"))
    step.prepare()
    step.chunk_files(step.grid().task((0,)))[0].unlink()
    with pytest.raises(stages.StepError, match="1 of"):
        stages.run_tasks(step, step.unfinished(), log=lambda line: None)
    assert "the sample store lacks 1 chunk files of these sites" in capsys.readouterr().err
    # the other tasks ran, and the refused one wrote nothing
    assert [t.index for t in step.unfinished()] == [(0,)]


def test_nulls_are_refused_only_where_they_are_kept(sampled, capsys):
    paths = sampled()
    raw = xr.open_zarr(paths.input("slr_samples"), chunks=None).load()
    site = int(nearest(paths)[0])
    # ssp2 of wf_2 is left out, so a null there is never read into the store
    raw.sea_level_change[{"location": site, "scenario": 1, "workflow": 1}] = np.nan
    chunks = {"sea_level_change": {"chunks": (3, 4, len(DECADES), 1, len(WORKFLOWS))}}
    raw.to_zarr(paths.input("slr_samples"), zarr_format=2, mode="w", encoding=chunks)
    assert not build(paths).unfinished()

    raw.sea_level_change[{"location": site, "scenario": 0, "workflow": 1}] = np.nan
    raw.to_zarr(paths.input("slr_samples"), zarr_format=2, mode="w", encoding=chunks)
    step = stages.load(paths.config, paths, paths.step("slr"))
    step.prepare(overwrite=True)
    with pytest.raises(stages.StepError):
        stages.run_tasks(step, step.unfinished(), log=lambda line: None)
    assert "nulls in the sample store" in capsys.readouterr().err


def test_a_step_runs_for_the_projects_of_its_stage_only(run, regional):
    paths, other = run(), regional()
    with pytest.raises(cfg.ConfigError, match="the stages of inequality do not produce it"):
        stages.load(paths.config, paths, other.step("slr"))
    calc = paths.step(f"calc:{paths.config.scenarios[0].id}")
    with pytest.raises(cfg.ConfigError, match="the stages of regional-scc do not produce it"):
        stages.load(other.config, other, calc)
    # another engine of the project is offered the same stages: this one stops at the
    # store of samples, which is not there
    fixed = regional(overrides=["engine=pyciam-dike-km2"])
    with pytest.raises(cfg.ConfigError, match="slr reads samples, which does not exist"):
        stages.load(fixed.config, fixed, fixed.step("slr"))
    with pytest.raises(cfg.ConfigError, match="the stages of regional-scc do not produce it"):
        stages.load(fixed.config, fixed, calc)


SITES = [("10_5", 10, 5), ("11_5", 11, 5), ("12_-3", 12, -3)]
NO_VLM_YEARS = [2010, 2020, 2030, 2040, 2050]


@pytest.fixture
def still(regional, monkeypatch):
    """Regional run paths with a sea level store of three sites, as stage 1's first step
    leaves it, and a store of sea level without land motion on a grid."""
    monkeypatch.setattr(slr, "LAND_MOTION_CHUNK", 2)
    paths = regional()
    rng = np.random.default_rng(5)
    sea = xr.Dataset(
        {
            "lsl_msl05": (
                ("site_id", "sample", "year", "scenario"),
                rng.integers(-500, 3000, (len(SITES), 4, len(DECADES), 3)).astype("int16"),
                {"units": "mm"},
            )
        },
        coords={
            "site_id": [name for name, _, _ in SITES],
            "lon": ("site_id", [lon for _, lon, _ in SITES]),
            "lat": ("site_id", [lat for _, _, lat in SITES]),
            "sample": np.arange(4, dtype="int16"),
            "year": np.array(DECADES, dtype="int16"),
            "scenario": ["ssp126_wf_2f", "ssp245_wf_2f", "ssp585_wf_2f"],
        },
    )
    sea.to_zarr(paths.slr("local"), zarr_format=2, encoding={"lsl_msl05": {"chunks": (2, 4, 3, 3)}})
    lons, lats = np.arange(9.0, 14.0), np.arange(-4.0, 7.0)
    shape = (4, len(NO_VLM_YEARS), len(lons), len(lats))
    no_vlm = xr.Dataset(
        {
            "sea_level_change": (
                ("samples", "years", "lon", "lat"),
                (rng.integers(-4000, 12000, shape) / 4).astype("float32"),
            )
        },
        coords={"samples": np.arange(4), "years": NO_VLM_YEARS, "lon": lons, "lat": lats},
    )
    no_vlm.to_zarr(paths.input("slr_no_vlm"), zarr_format=2)
    return paths


def land_motion(paths):
    step = stages.load(paths.config, paths, paths.step("slr-ncc"))
    step.prepare()
    stages.run_tasks(step, step.unfinished(), log=lambda line: None)
    return step


def test_the_plan_adds_the_sea_level_without_climate_change(regional):
    paths = regional()
    step = paths.step("slr-ncc")
    assert step.stage == 1 and dict(step.writes) == {"slr": paths.slr("local")}
    assert dict(step.reads) == {"slr": paths.slr("local"), "no_vlm": paths.input("slr_no_vlm")}
    names = [s.name for s in paths.plan()]
    assert names.index("slr") < names.index("slr-ncc") < names.index("refa:income-local")
    # a store that is given whole has it already
    given = regional(existing=["slr=/somewhere/sea.zarr"])
    assert "slr-ncc" not in [s.name for s in given.plan()]


def test_without_climate_change_is_one_scenario_less_the_one_without_land_motion(still):
    paths = still
    before = xr.open_zarr(paths.slr("local"), chunks=None).load()
    assert "lsl_ncc_msl05" not in before
    step = stages.load(paths.config, paths, paths.step("slr-ncc"))
    assert list(step.templates()) and len(step.grid()) == 2
    step.prepare()
    assert not step.templates() and len(step.unfinished()) == 2
    stages.run_tasks(step, step.shard(1, 2), log=lambda line: None)
    assert [t.index for t in step.unfinished()] == [(0,)]
    land_motion(paths)
    after = xr.open_zarr(paths.slr("local"), chunks=None).load()
    moved = after.lsl_ncc_msl05
    assert moved.dims == ("site_id", "sample", "year") and moved.dtype == "int16"
    assert moved.attrs["units"] == "mm" and moved.encoding["chunks"][0] == 2
    # the first step's variable is as it was
    xr.testing.assert_identical(after.lsl_msl05, before.lsl_msl05)
    no_vlm = xr.open_zarr(paths.input("slr_no_vlm"), chunks=None).sea_level_change
    for name, lon, lat in SITES:
        still_sea = no_vlm.sel(lon=lon, lat=lat, years=DECADES).transpose("samples", "years").values
        total = before.lsl_msl05.sel(site_id=name, scenario="ssp245_wf_2f").values
        # each in whole millimetres towards zero before the difference
        np.testing.assert_array_equal(moved.sel(site_id=name).values, total - np.trunc(still_sea))
    assert (no_vlm.values != np.trunc(no_vlm.values)).any()


def test_a_site_off_the_grid_without_land_motion_is_refused(still, capsys):
    paths = still
    no_vlm = xr.open_zarr(paths.input("slr_no_vlm"), chunks=None).load()
    no_vlm.sel(lat=[y for y in no_vlm.lat.values if y != -3]).to_zarr(
        paths.input("slr_no_vlm"), zarr_format=2, mode="w"
    )
    with pytest.raises(stages.StepError):
        land_motion(paths)
    assert "has no site 12, -3" in capsys.readouterr().err


def test_nulls_without_land_motion_are_refused(still, capsys):
    paths = still
    no_vlm = xr.open_zarr(paths.input("slr_no_vlm"), chunks=None).load()
    no_vlm.sea_level_change.loc[{"lon": 11, "lat": 5, "samples": 2, "years": 2030}] = np.nan
    no_vlm.to_zarr(paths.input("slr_no_vlm"), zarr_format=2, mode="w")
    with pytest.raises(stages.StepError):
        land_motion(paths)
    assert "nulls without land motion at 11, 5" in capsys.readouterr().err


def test_a_store_is_whole_when_every_chunk_is_written(still):
    paths = still
    stages.whole(paths.slr("local"), "lsl_msl05")
    with pytest.raises(stages.StepError, match="has no lsl_ncc_msl05"):
        stages.whole(paths.slr("local"), "lsl_msl05", "lsl_ncc_msl05")
    step = stages.load(paths.config, paths, paths.step("slr-ncc"))
    step.prepare()
    with pytest.raises(stages.StepError, match="2 chunks of lsl_ncc_msl05 are not written"):
        stages.whole(paths.slr("local"), "lsl_msl05", "lsl_ncc_msl05")
