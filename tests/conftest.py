"""A run on small synthetic stores, with pyCIAM's model calls replaced by arithmetic."""

import importlib.metadata
import json
import os
import shutil
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from pyciam_hpc import cli
from pyciam_hpc import config as cfg
from pyciam_hpc.paths import RunPaths

# seg_00002 has two regions, which fall in different chunks of two
SEGS = ["seg_00001", "seg_00002", "seg_00002", "seg_00003", "seg_00004"]
REGIONS = ["IR_1", "IR_1", "IR_2", "IR_3", "IR_3"]
SEG_IRS = [f"{s}_{r}" for s, r in zip(SEGS, REGIONS, strict=True)]
SEG_COUNTRY = ["USA", "MEX", "MEX", "MEX", "CAN"]
COUNTRIES = ["CAN", "FRA", "MEX", "USA"]
YEARS = np.arange(2000, 2031)
SSPS, IAMS = ["SSP2", "SSP3"], ["IIASA", "OECD"]
SCENARIOS = ["tlim2.0", "tlim3.0"]
SAMPLES = np.arange(1, 7)
OVERRIDES = [
    "output.years=[2010, 2020]",
    'output.ssps=["SSP2", "SSP3"]',
    "chunks.refa_seg=2",
    "chunks.sample=3",
    "chunks.optimize_sample=6",
]


ROOT = Path(__file__).resolve().parents[1]


def installed_pyciam():
    """The engine whose pyCIAM this environment holds: an environment holds one."""
    dist = importlib.metadata.distribution("python-ciam")
    commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
    sources = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["uv"]["sources"]
    return next(s["group"] for s in sources["python-ciam"] if s["rev"] == commit)


def runs_project(project):
    """Whether the stages of a project call that pyCIAM."""
    engine = ROOT / "config" / "engines" / f"{installed_pyciam()}.toml"
    return project in tomllib.loads(engine.read_text())["projects"]


def needs_project(project):
    """For a test that calls pyCIAM itself as the stages of a project do, which only the
    environments of its engines can."""
    reason = f"the stages of {project} do not run with this pyCIAM"
    return pytest.mark.skipif(not runs_project(project), reason=reason)


def write_v3(ds, path, **kwargs):
    """Write a zarr v3 store with consolidated metadata, as the input stores are."""
    with warnings.catch_warnings():
        # zarr notes that consolidated metadata is not in the v3 specification
        warnings.simplefilter("ignore")
        ds.to_zarr(path, zarr_format=3, **kwargs)


def sliiders_ir(rng):
    """What stage 2 and pyCIAM's collapse read of the input store."""

    def by_region(*dims):
        sizes = {"elev": 3, "return_period": 2, "params": 2}
        return (("seg_ir", *dims), rng.uniform(1, 2, (len(SEG_IRS), *(sizes[d] for d in dims))))

    def by_country(*dims):
        sizes = {"year": len(YEARS), "ssp": len(SSPS), "iam": len(IAMS)}
        return (("country", *dims), rng.uniform(1, 2, (len(COUNTRIES), *(sizes[d] for d in dims))))

    trend = ("year", "ssp", "iam")
    ds = xr.Dataset(
        {
            "K_2014": by_region("elev"),
            "pop_2014": by_region("elev"),
            "landarea": by_region("elev"),
            "wetland": by_region("elev"),
            "length": by_region(),
            "surge_height": by_region("return_period"),
            "gumbel_params": by_region("params"),
            "seg_lon": by_region(),
            "seg_lat": by_region(),
            "seg": ("seg_ir", np.array(SEGS, dtype=object)),
            "seg_country": ("seg_ir", np.array(SEG_COUNTRY, dtype=object)),
            "impact_region": ("seg_ir", np.array(REGIONS, dtype=object)),
            "vsl": (("seg_ir", *trend), rng.uniform(1, 2, (5, len(YEARS), 2, 2))),
            "mobcapfrac": by_country(),
            "pc": by_country(),
            "pop_scale": by_country(*trend),
            "K_scale": by_country(*trend),
            "interior": by_country(*trend),
            "wetlandservice": by_country(*trend),
            "ypcc": by_country(*trend),
        },
        coords={
            "seg_ir": np.array(SEG_IRS, dtype=object),
            "country": np.array(COUNTRIES, dtype=object),
            "year": YEARS,
            "ssp": np.array(SSPS, dtype=object),
            "iam": np.array(IAMS, dtype=object),
            "elev": [0.5, 1.5, 2.5],
            "return_period": [10, 100],
            "params": np.array(["loc", "scale"], dtype=object),
        },
    )
    ds["rho"] = ds.ypcc / (ds.ypcc + ds.ypcc.sel(country="USA", year=2000, drop=True))
    return ds


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run paths over a copy of config/ whose site keeps everything under tmp_path."""
    config_dir = shutil.copytree(cfg.CONFIG_DIR, tmp_path / "config")
    (config_dir / "sites" / "test.toml").write_text(
        f"""
name = "test"
read_only = ["{{inputs}}", "{{project}}/references", "{{cil}}/gcp"]

[roots]
cil = "{tmp_path}/cil"
project = "{{cil}}/coastal/pyciam"
inputs = "{{project}}/inputs"
outputs = "{{project}}/outputs"
work = "{tmp_path}/work"

[slurm]
account = "cil"
rounds = 2
setup = ""
command = "pyciam-hpc"

[slurm.partitions]
cil = {{ qos = "cil", nodes = 1, node_cores = 2, node_mem = "64G", hours = 48, jobs = 0 }}
amd = {{ qos = "amd-qos", nodes = 2, node_cores = 2, node_mem = "64G", hours = 36, jobs = 6 }}

[slurm.images]
inequality = "{{project}}/containers/test.sif"
regional-scc = "{{project}}/containers/test.sif"
pyciam-dike-km2 = "{{project}}/containers/test.sif"

[slurm.jobs]
gate = {{ task_seconds = 300, mem = "4G" }}
stores = {{ task_seconds = 300, mem = "8G" }}
socioeconomics = {{ task_seconds = 60, mem = "8G" }}
sliiders = {{ task_seconds = 60, mem = "16G" }}
sliiders-seg = {{ task_seconds = 60, mem = "16G" }}
refa = {{ task_seconds = 120, mem = "4G", shards = 2 }}
calc = {{ task_seconds = 54, mem = "4G", shards = 3, cpus = 1 }}
optimize = {{ task_seconds = 15, mem = "4G", shards = 500 }}
aggregate = {{ task_seconds = 900, mem = "32G", cpus = 2 }}

[slurm.projects.regional-scc]
adapt = {{ task_seconds = 7, mem = "1G", task_mem = "500M", shards = 3 }}
aggregate = {{ task_seconds = 60, mem = "4G" }}
percapita = {{ task_seconds = 120, mem = "4G" }}
combine = {{ task_seconds = 300, mem = "4G" }}
gmsl = {{ task_seconds = 30, mem = "2G" }}
"""
    )
    (config_dir / "subsets" / "pair.toml").write_text(
        '[subset]\nname = "pair"\nsegments = ["seg_00003", "seg_00001"]\nsamples = 3\n'
    )
    monkeypatch.setattr(cfg, "CONFIG_DIR", config_dir)

    def make(scenarios=("fulladapt",), overrides=(), **kwargs):
        config = cfg.resolve(
            "test", "inequality", overrides=[*OVERRIDES, *overrides], scenarios=scenarios, **kwargs
        )
        return RunPaths(config, "r1")

    paths = make()
    rng = np.random.default_rng(0)
    # zarr v3 with variable-length strings, as the input store is
    write_v3(sliiders_ir(rng), paths.input("sliiders_ir"))
    slr = xr.Dataset(
        {"lsl_msl05": (("scenario", "sample"), rng.uniform(0, 1, (2, len(SAMPLES))))},
        coords={"scenario": np.array(SCENARIOS, dtype=object), "sample": SAMPLES},
    )
    slr.to_zarr(paths.slr("local"), zarr_format=2)
    slr.to_zarr(paths.slr("global"), zarr_format=2)
    for name in ("surge_lookup_seg", "surge_lookup_seg_ir"):
        write_v3(xr.Dataset({"x": ("a", [1.0])}), paths.input(name))
    xr.Dataset(coords={"gadmid": [1, 3]}).to_zarr(paths.input("coastal_gadmids"), zarr_format=2)
    return make


@pytest.fixture
def regional(run):
    """Run paths of the regional-scc project over the same stores, with the income and
    population of the input store unless `source` is the panel."""

    def make(scenarios=("optimal",), overrides=(), source="store", **kwargs):
        config = cfg.resolve(
            "test",
            "regional-scc",
            overrides=[*OVERRIDES, f'socioeconomics.source="{source}"', *overrides],
            scenarios=scenarios,
            **kwargs,
        )
        return RunPaths(config, "r1")

    return make


def refa_value(seg, sample):
    return int(seg[-1]) + sample / 100


def npv_value(case, region, scenario, sample, ssp, iam):
    """A different least-cost case from cell to cell, and never a tie."""
    scen = ["ncc_ar6", *SCENARIOS].index(scenario)
    cell = SEG_IRS.index(region) * 7 + scen * 5 + sample + SSPS.index(ssp) * 3 + IAMS.index(iam)
    return 1000.0 + ((case * 37 + cell * 11) % 101) * 10 + case / 7


def get_refa(fts_map, output_path, econ_input_path, slr_input_path, params, **kwargs):
    from pyCIAM.io import save_to_zarr_region

    segs, samples = fts_map
    assert set(segs) <= set(xr.open_zarr(econ_input_path).seg.values)
    # as pyCIAM, which squeezes a dimension of one element away before it selects on it
    if len(segs) == 1 or len(samples) == 1:
        raise KeyError("'seg' is not a valid dimension or coordinate")
    values = [[refa_value(seg, sample) for sample in samples] for seg in segs]
    refa = xr.DataArray(
        values, dims=("seg", "sample"), coords={"seg": segs, "sample": samples}, name="refA"
    )
    refa["case"] = (("seg", "sample"), np.zeros_like(values, dtype="uint8"))
    save_to_zarr_region(refa, output_path, storage_options=kwargs["storage_options"])


def calc_all_cases(fts_map, params, econ_input_path, slr_input_paths, **kwargs):
    from pyCIAM.constants import COSTTYPES, SOLVCASES

    regions, samples = fts_map
    assert kwargs["output_path"] is None
    # as pyCIAM reads refA
    segs = ["_".join(r.split("_")[:2]) for r in regions]
    refa = xr.open_zarr(kwargs["refA_path"], chunks=None).refA.sel(seg=segs).drop_vars("case")
    assert refa.sel(sample=list(samples)).notnull().all()
    scenarios = ["ncc_" + kwargs["slr_names"][0], *SCENARIOS]
    coords = {
        "case": SOLVCASES,
        "seg_ir": list(regions),
        "scenario": scenarios,
        "sample": list(samples),
        "ssp": SSPS,
        "iam": IAMS,
    }
    npv = xr.DataArray(
        np.zeros([len(v) for v in coords.values()]), dims=list(coords), coords=coords
    )
    for index in np.ndindex(npv.shape):
        labels = [v[i] for v, i in zip(coords.values(), index, strict=True)]
        npv.values[index] = npv_value(index[0], *labels[1:])
    year = xr.DataArray(np.arange(2005, 2031), dims="year", coords={"year": np.arange(2005, 2031)})
    costtype = xr.DataArray(np.arange(1, 7), dims="costtype", coords={"costtype": COSTTYPES})
    costs = npv * costtype / 21 * (1 + (year - 2005) / 100)
    return xr.Dataset({"costs": costs.transpose("seg_ir", ...), "npv": npv})


@pytest.fixture
def model(monkeypatch):
    """pyCIAM's get_refA and calc_all_cases, with arithmetic in place of the model."""
    if not runs_project("inequality"):
        pytest.skip("the stages it stands in for do not run with this pyCIAM")
    import pyCIAM.run

    monkeypatch.setattr(pyCIAM.run, "get_refA", get_refa)
    monkeypatch.setattr(pyCIAM.run, "calc_all_cases", calc_all_cases)


def pool_runner(*args, fail=None, die=None):
    """cli._runner for a process of a pool, which starts without the model fixture's
    patches. Its runner fails the task at index `fail` and dies on the one at `die`."""
    import pyCIAM.run

    pyCIAM.run.get_refA, pyCIAM.run.calc_all_cases = get_refa, calc_all_cases
    runner = cli._runner(*args)
    run = runner.run

    def checked(task):
        if task.index == die:
            os._exit(1)
        if task.index == fail:
            raise RuntimeError("no luck")
        return run(task)

    runner.run = checked
    return runner
